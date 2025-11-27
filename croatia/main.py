import argparse
import subprocess
import sys
import os

# List of scripts in order
scripts = [
    "Croatia_Masks_EDA.py",
    "Croatia_MinorityTechniques.py",
    "Croatia_Segmentation_UNet.py",
    "Croatia_Replication2.py",
    "Croatia_Replication3_LossFn.py",
    "Croatia_Evaluation1_1.py",
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step",
        type=int,
        default=-1,
        help="Step number to run (1-6), or -1 for all"
    )
    args = parser.parse_args()

    # Scripts are stored inside the "scripts" folder
    script_dir = os.path.join(os.path.dirname(__file__), "scripts")

    results = {}

    if args.step == -1:
        # Run all scripts sequentially
        for script in scripts:
            script_path = os.path.join(script_dir, script)
            print(f"Running {script} ...")
            result = subprocess.run([sys.executable, script_path])
            results[script] = result.returncode
            if result.returncode != 0:
                print(f"❌ {script} failed with exit code {result.returncode}\n")
            else:
                print(f"✅ {script} completed successfully\n")
    else:
        idx = args.step - 1
        if 0 <= idx < len(scripts):
            script = scripts[idx]
            script_path = os.path.join(script_dir, script)
            print(f"Running {script} ...")
            result = subprocess.run([sys.executable, script_path])
            results[script] = result.returncode
            if result.returncode != 0:
                print(f"❌ {script} failed with exit code {result.returncode}")
            else:
                print(f"✅ {script} completed successfully")
        else:
            print("Invalid step number. Please choose between 1 and 6, or -1 for all.")

    # Print summary at the end
    if args.step == -1:
        print("\n========== SUMMARY ==========")
        for script, code in results.items():
            status = "✅ Success" if code == 0 else f"❌ Failed ({code})"
            print(f"{script}: {status}")
        print("=============================\n")

