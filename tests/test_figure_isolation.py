"""No test sees a figure that an earlier test left open (`conftest.py`)."""

import matplotlib.pyplot as plt


def test_leaves_a_figure_open():
    plt.figure()


def test_sees_no_figure_from_the_test_before():
    # Runs after the test above: a module's tests share a worker and keep their order.
    assert plt.get_fignums() == []
