"""CA-formula adaptation of the public Hoyeung drag, preserving every atom.

Only complete protein Cn single-interface orbits are supported initially.
No energy search, pose window, independent atom displacement or scaffold warp.
"""
from __future__ import annotations
import copy, random
import torch
from rfd3.inference.symmetry.constraint_runtime import ConstraintProposalResult


class HoyeungCARigidController:
    def __init__(self, features, orbit_controller, fixed_mask, *, weight=1.0, random_drag=True):
        self.controller=orbit_controller
        if len(orbit_controller.motifs)!=1:
            raise ValueError('hoyeung_ca_rigid currently requires one complete interface orbit')
        self.motif=orbit_controller.motifs[0]
        self.base=orbit_controller.base_target.clone()
        if self.base.shape[0]!=1 or not str(features.get('symmetry_id','')).upper().startswith('C'):
            raise ValueError('hoyeung_ca_rigid requires explicit protein Cn and batch one')
        self.fixed=torch.as_tensor(fixed_mask,dtype=torch.bool,device=self.base.device)
        self.groups=self.motif.group_atom_indices
        n=len(self.groups)
        if n<3 or int(str(features['symmetry_id']).upper()[1:])!=n:
            raise ValueError('hoyeung_ca_rigid currently requires a complete Cn orbit with n>=3')
        union=torch.unique(self.groups.flatten())
        if not torch.equal(union,torch.where(self.fixed)[0]):
            raise ValueError('Every supplied fixed atom must belong to the complete seed orbit')
        self.is_ca=torch.as_tensor(features['is_ca'],dtype=torch.bool,device=self.base.device)
        atom_token=torch.as_tensor(features['atom_to_token_map'],dtype=torch.long,device=self.base.device)
        asym=torch.as_tensor(features['asym_id'],dtype=torch.long,device=self.base.device)[atom_token]
        protein=torch.as_tensor(features['is_protein'],dtype=torch.bool,device=self.base.device)[atom_token]
        if not bool(protein.all()):
            raise ValueError('hoyeung_ca_rigid has no ligand/nonprotein CA binding; do not silently omit atoms')
        # Require complete residues, not partially fixed backbone-only subsets
        # of a supplied residue whose other actual atoms could be denoised.
        present=~torch.as_tensor(features.get('is_virtual',torch.zeros_like(self.fixed)),dtype=torch.bool,device=self.base.device)
        for token in torch.unique(atom_token[self.fixed]):
            if not bool(self.fixed[(atom_token==token)&present].all()):
                raise ValueError('All atoms of every supplied seed residue must be fixed')
        self.seed_ca=[g[self.is_ca[g]] for g in self.groups]
        chains=torch.unique(asym[self.is_ca],sorted=True)
        if len(chains)!=n:raise ValueError('Cn scaffold must have one generated protein ASU per copy')
        self.chain_ids=[int(c) for c in chains]
        self.chain_ca=[torch.where(self.is_ca & (asym==c))[0] for c in chains]
        self.generated_ca=[ids[~self.fixed[ids]] for ids in self.chain_ca]
        counts=[len(g) for g in self.generated_ca]
        if not counts or min(counts)<=0 or len(set(counts))!=1 or len({len(c) for c in self.chain_ca})!=1:
            raise ValueError('Generated ASUs must have equal nonzero CA counts')
        self.incident=[]
        for ca in self.seed_ca:
            owners=torch.unique(asym[ca]).tolist()
            if len(owners)!=2:raise ValueError('Each complete seed must touch exactly two actual scaffold ASUs')
            self.incident.append([self.chain_ids.index(int(c)) for c in owners])
        for j in range(n):
            if sum(j in pair for pair in self.incident)!=2:
                raise ValueError('Seed/scaffold incidence is not a closed adjacent cycle')
        reached={0}
        while True:
            expanded=reached|{b for pair in self.incident if reached.intersection(pair) for b in pair}
            if expanded==reached:break
            reached=expanded
        if len(reached)!=n:
            raise ValueError('Seed/scaffold incidence must be one connected Cn cycle')
        self.rotations=torch.stack([orbit_controller.sym_transforms[int(i)][0] for i in self.motif.group_transform_ids])
        self.translations=torch.stack([orbit_controller.sym_transforms[int(i)][1] for i in self.motif.group_transform_ids])
        self.total=torch.zeros(3,dtype=torch.float64,device=self.base.device)
        self.reference=self.motif.template_master[0].double().clone()
        self.reference_distances=torch.pdist(self.reference)
        self.weight=float(weight);self.random_drag=bool(random_drag)
        if not 0<self.weight<100:raise ValueError('Invalid Hoyeung motif weight')
        self.initial_contacts=None;self.steps=[];self.maximum_internal_error=0.0

    def contacts(self, coordinates):
        ca=self.chain_ca[0];xyz=coordinates[0,ca]
        counts=(torch.sqrt(torch.sum((xyz[:,None]-xyz)**2,dim=-1))<=8.0).sum(dim=0)
        return counts[self.fixed[ca]].sum()

    def initialize(self, coordinates):
        self.initial_contacts=int(self.contacts(coordinates).item())
        if self.initial_contacts<=0:raise ValueError('Undefined initial CA contact ratio')

    def _target(self, total):
        target=self.base.clone()
        master=self.reference+total[None]
        for g,R,t in zip(self.groups,self.rotations,self.translations,strict=True):
            target[0,g]=(master@R.double().T+t.double()).to(target.dtype)
        return target

    def assert_geometry(self, coordinates, target=None):
        if not torch.isfinite(coordinates).all():raise ValueError('Nonfinite CA-rigid state')
        expected=self._target(self.total) if target is None else target
        maximum=float(torch.max(torch.abs(coordinates[:,self.fixed]-expected[:,self.fixed])).item())
        if maximum>1e-5:raise ValueError('Complete seed fixed-target mismatch')
        error=0.0
        for g in self.groups:
            distance=torch.pdist(coordinates[0,g].double())
            error=max(error,float(torch.max(torch.abs(distance-self.reference_distances)).item()))
        if error>1e-4:raise ValueError(f'Complete seed internal geometry changed: {error} A')
        self.maximum_internal_error=max(self.maximum_internal_error,error)
        return error

    def proposal(self, coordinates, *, step_num, total_steps, rollback_conditioning):
        if self.initial_contacts is None:raise RuntimeError('CA-rigid initial contacts not captured')
        if step_num==0:
            self.steps.append({'step_num':0,'skipped_first_step':True,'random_draw_consumed':False})
            return None
        if not 0<step_num<total_steps:raise ValueError('Invalid CA drag step')
        self.assert_geometry(coordinates)
        contacts=self.contacts(coordinates)
        if contacts<=0:raise ValueError('Undefined CA contact ratio; abort trajectory')
        q=random.randint(5,15)*.1 if self.random_drag else 1.0
        # Integer-tensor division follows the source's float contact ratio.
        ratio=torch.as_tensor(self.initial_contacts,device=contacts.device)/contacts
        fraction=len(self.generated_ca[0])/len(self.chain_ca[0])
        factor=q*ratio*self.weight/total_steps*fraction
        centers=torch.stack([coordinates[0,g].mean(dim=0) for g in self.generated_ca])
        motifs=torch.stack([coordinates[0,ca].mean(dim=0) for ca in self.seed_ca])
        goals=torch.stack([(centers[a]+centers[b])/2 for a,b in self.incident])
        raw=(goals-motifs)*factor
        canonical=torch.einsum('gji,gj->gi',self.rotations,raw)
        master=canonical.mean(dim=0)
        copied=torch.einsum('gij,j->gi',self.rotations,master)
        disagreement=float(torch.max(torch.abs(raw-copied)).item())
        if disagreement>1e-4:raise ValueError('CA proposal/copy binding is not symmetry equivalent')
        total=self.total+master.double();target=self._target(total)
        candidate=coordinates.clone();candidate[:,self.fixed]=target[:,self.fixed]
        error=self.assert_geometry(candidate,target)
        actual=torch.stack([(candidate[0,ca]-coordinates[0,ca]).mean(dim=0) for ca in self.seed_ca])
        ca_error=float(torch.max(torch.abs(actual-raw)).item())
        if ca_error>1e-4:raise ValueError("Applied CA displacement differs from original formula")
        previous_total=self.total.clone();previous_pose=self.controller._mobile_pose_snapshot()
        count=len(self.controller._diagnostic_trajectory);old_calls=self.controller.update_calls
        old_active=self.controller.active_window_calls;old_steps=len(self.steps)
        trace={'step_num':step_num,'application_phase':'after_EDM_churn_before_denoiser',
            'q':q,'initial_contacts':self.initial_contacts,'current_contacts':int(contacts.item()),
            'contact_ratio':float(ratio.item()),'generated_fraction':fraction,'coefficient':float(factor.item()),
            'raw_copy_delta':raw.detach().cpu().tolist(),'master_delta':master.detach().cpu().tolist(),
            'copy_symmetry_roundoff_A':disagreement,'CA_formula_max_error_A':ca_error,'all_atom_pair_distance_error_A':error,
            'generated_coordinates_unchanged':True,'accepted':True,'rotation_update':'identity'}
        def commit():
            self.total=total
            self.motif.state.translation=total[None].to(self.motif.state.translation.dtype)
            self.controller.update_calls+=1;self.controller.active_window_calls+=1
            self.controller.last_update_applied=True
            self.controller._diagnostic_trajectory.append(self.controller._diagnostic_snapshot(
                progress=step_num/max(total_steps-1,1),window_weight=1.0,
                extra={'proposal_source':'hoyeung_ca_rigid','applied':True,'ca_rigid_step':trace}))
            self.steps.append(trace)
        def rollback():
            self.total=previous_total;self.controller._restore_mobile_pose_snapshot(previous_pose)
            del self.controller._diagnostic_trajectory[count:];del self.steps[old_steps:]
            self.controller.update_calls=old_calls;self.controller.active_window_calls=old_active
            rollback_conditioning()
        def validate(value,hard_target):self.assert_geometry(value,hard_target)
        return ConstraintProposalResult(target=target,applied=True,coordinates=candidate,
            coordinates_final=True,validate_final=validate,commit=commit,rollback=rollback)

    def diagnostics(self):
        return {'protocol':'hoyeung_ca_rigid','version':1,'source_equivalence':'CA formula conditional on same CA state; not atom-slot/full-model trajectory equivalence',
            'application_phase':'after_EDM_churn_before_denoiser','first_step_skipped':True,
            'initial_contacts':self.initial_contacts,'incident_asym_ids':[[self.chain_ids[a],self.chain_ids[b]] for a,b in self.incident],
            'all_supplied_atoms_per_seed':int(self.groups.shape[1]),'copy_count':len(self.groups),
            'maximum_internal_pair_distance_error_A':self.maximum_internal_error,
            'internal_geometry_tolerance_A':1e-4,'maximum_translation':None,'rotation_update':'identity',
            'failure_policy':'abort and retain attempt; no step veto/refill','steps':self.steps}
