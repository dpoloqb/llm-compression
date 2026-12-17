import pytest

from tests.e2_checks import check_gram, check_merge, check_blocks, check_controls, check_curve


@pytest.mark.parametrize("index", [0, 1])
def test_activation_hook(index):
    check_gram(index)


def test_dead_and_live():
    check_merge()


def test_sequential_compression():
    check_blocks()


def test_controls():
    check_controls()


def test_curve():
    check_curve()
