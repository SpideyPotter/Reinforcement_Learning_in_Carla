"""PPO with a training-only BC reference penalty and human imitation updates.

The reference never supplies simulator actions. Inference is one learned actor.
"""
import copy
import torch
from torch.nn import functional as F
from torch.distributions import kl_divergence
from stable_baselines3 import PPO


class AnchoredPPO(PPO):
    def set_imitation_anchor(self,policy,x,y,w):
        self._bc_reference=copy.deepcopy(policy).to(self.device)
        self._bc_reference.set_training_mode(False)
        for parameter in self._bc_reference.parameters():parameter.requires_grad_(False)
        self._bc_x=x.to(self.device);self._bc_y=y.to(self.device);self._bc_w=w.to(self.device)
        self.anchor_updates=0
        self.anchor_contract=dict(steering_reference_weight=2.,pedal_reference_weight=.1,
                                  human_imitation_weight=.1,auxiliary_updates_per_rollout=20)

    def _excluded_save_params(self):
        return super()._excluded_save_params()+['_bc_reference','_bc_x','_bc_y','_bc_w']

    def train(self):
        super().train()
        if not hasattr(self,'_bc_reference'):return
        rollout=torch.as_tensor(self.rollout_buffer.observations.reshape(-1,*self.observation_space.shape),device=self.device)
        for _ in range(20):
            indices=torch.randint(len(self._bc_x),(256,),device=self.device)
            onpolicy=torch.randint(len(rollout),(256,),device=self.device)
            observations=torch.cat((self._bc_x[indices],rollout[onpolicy]))
            with torch.no_grad():reference=self._bc_reference.get_distribution(observations)
            current=self.policy.get_distribution(observations)
            # Anchor the steering mean while allowing PPO to learn its exploration variance.
            steering=((current.steer.mean-reference.steer.mean)**2/(2*reference.steer.variance)).mean()
            pedals=(kl_divergence(reference.throttle_gate,current.throttle_gate)+
                    reference.throttle_gate.probs*kl_divergence(reference.throttle,current.throttle)+
                    kl_divergence(reference.brake_gate,current.brake_gate)+
                    reference.brake_gate.probs*kl_divergence(reference.brake,current.brake)).mean()
            target=self._bc_y[indices];weight=self._bc_w[indices]
            imitation=25*F.smooth_l1_loss(current.steer.mean[:256,0],target[:,0],reduction='none',beta=.1)
            imitation+=F.binary_cross_entropy_with_logits(current.throttle_gate.logits[:256],(target[:,1]>.03).float(),reduction='none')
            imitation+=F.binary_cross_entropy_with_logits(current.brake_gate.logits[:256],(target[:,2]>.03).float(),reduction='none')
            imitation+=(current.throttle.mean[:256]*current.throttle_gate.probs[:256]-target[:,1])**2
            imitation+=(current.brake.mean[:256]*current.brake_gate.probs[:256]-target[:,2])**2
            loss=2*steering+.1*pedals+.1*(imitation*weight).mean()
            self.policy.optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
            self.policy.optimizer.step();self.anchor_updates+=1
        self.last_anchor_stats=dict(steering_reference_loss=float(steering.detach()),pedal_reference_kl=float(pedals.detach()),
                                    imitation_loss=float((imitation*weight).mean().detach()),updates=self.anchor_updates)
        self.logger.record('train/steering_reference_loss',self.last_anchor_stats['steering_reference_loss'])
        self.logger.record('train/pedal_reference_kl',self.last_anchor_stats['pedal_reference_kl'])
