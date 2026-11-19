from .base_dataset import BaseDataset


class MyRLDataset(BaseDataset):
    """Stock UniTraj sample, one per focal agent, in the focal agent's frame.
    See MyRL.encode / MyRL.reward for the input_dict keys that are used."""

    def __init__(self, config=None, is_validation=False):
        super().__init__(config, is_validation)
