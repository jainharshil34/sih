"""Historical before/after command, now backed by the independent outage evaluator."""

from pathlib import Path

from navresilient.evaluate import evaluate


def generate_before_after(s_csv, outage_start=60.0, outage_len=60.0,
                          out_png="figures/before_after_comparison.png", *, map_path=None):
    output = Path(out_png)
    report = evaluate(s_csv, None, outage_start, outage_len, str(output.parent), map_path=map_path)
    generated = output.parent / f"position_plot_{report['drive']}.png"
    if generated != output:
        import shutil
        shutil.copyfile(generated, output)
    return report


if __name__ == "__main__":
    from navresilient.evaluate_drift import main
    main()
