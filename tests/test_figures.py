import os


def test_resolvability_figure_is_written(tmp_path):
    from evalprotocol.examples import make_figures

    paths = make_figures.fig_resolvability(str(tmp_path))
    assert len(paths) == 2
    for p in paths:
        assert os.path.exists(p) and os.path.getsize(p) > 1000
        assert p.endswith((".pdf", ".png"))
