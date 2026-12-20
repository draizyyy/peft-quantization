import torch

from data import make_blocks, sha256_tensor, training_batches


def test_blocks():
    assert make_blocks(list(range(11)), 4).tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_same_seed_same_batches():
    blocks = make_blocks(list(range(1000)), 10)
    a = training_batches(blocks, 42, 4, 2, 3)
    b = training_batches(blocks, 42, 4, 2, 3)
    assert a.shape == (4, 3, 2, 10)
    assert torch.equal(a, b)
    assert sha256_tensor(a) == sha256_tensor(b)
    assert sha256_tensor(a) != sha256_tensor(training_batches(blocks, 43, 4, 2, 3))


def test_no_repeat():
    blocks = make_blocks(list(range(1000)), 10)
    selected = training_batches(blocks, 42, 4, 2, 3).reshape(-1, 10)
    assert len(torch.unique(selected[:, 0])) == 24
