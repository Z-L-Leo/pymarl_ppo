from .q_learner import QLearner
from .coma_learner import COMALearner
from .qtran_learner import QLearner as QTranLearner
from .fac_coma_learner import FACCOMALearner
from .ppo_learner import PPOLearner
from .coma_learner_gae import COMALearner_gae
from .ppo_learner_gae import PPOLearner_gae
from .coma_learner_ppo import COMALearner_PPO

REGISTRY = {}

REGISTRY["q_learner"] = QLearner
REGISTRY["coma_learner"] = COMALearner
REGISTRY["qtran_learner"] = QTranLearner
REGISTRY["fac_coma_learner"] = FACCOMALearner
REGISTRY["ppo_learner"] = PPOLearner
REGISTRY["coma_learner_gae"] = COMALearner_gae
REGISTRY["ppo_learner_gae"] = PPOLearner_gae
REGISTRY["coma_learner_ppo"]  = COMALearner_PPO