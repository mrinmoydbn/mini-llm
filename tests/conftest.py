import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def limit_cpu_threads():
    """Small test tensors run faster without a large CPU thread pool."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)
