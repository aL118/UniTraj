from unitraj.models.autobot.autobot import AutoBotEgo
from unitraj.models.mtr.MTR import MotionTransformer
from unitraj.models.wayformer.wayformer import Wayformer
from unitraj.models.fmae.trainer_mae import TrainerMAE
from unitraj.models.fmae.trainer_forecast import TrainerForecast
from unitraj.models.emp.trainer_forecast import TrainerEMP
from unitraj.models.myrl.myrl import MyRL
try:
    # SMART needs waymo_open_dataset, which has no macOS wheels
    from unitraj.models.smart.smart import SMART
except ImportError as e:
    print(f'Cannot import SMART: {e}')
    SMART = None

__all__ = {
    'autobot': AutoBotEgo,
    'wayformer': Wayformer,
    'MTR': MotionTransformer,
    'MAE': TrainerMAE,
    'forecast': TrainerForecast,
    'EMP': TrainerEMP,
    'myrl': MyRL,
}
if SMART is not None:
    __all__['SMART'] = SMART


def build_model(config):
    model = __all__[config.method.model_name](
        config=config
    )

    return model
