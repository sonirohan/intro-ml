# Baseline (TDS, 2000 Hz) run: recovery and checks

Run everything on the VM, from the `final_project` folder, unless a step says otherwise.

## Status of the baseline run

- Training finished 40 epochs. Best validation CER: 23.2 (epoch 36).
- The test step was killed (status `137`, out of memory) and its results were never written.
- Recovery: run the test only, from the best checkpoint. Training is not repeated.

## 0. Make sure the auto-shutdown watcher is stopped

The watcher shuts the VM down a couple of minutes after the run's `time` file exists. Stop it first:

```
pkill -f "[u]ntil \["
sudo shutdown -c
```

## 1. Connect and go to the project

```
ssh nndl-final-project-vm1.us-central1-a.c247a-final-project-516401
cd ~/intro-ml/nn-deep-learning-c147/final_project
conda activate emg
```

If `ssh` fails because the VM's IP changed, use `gcloud compute ssh nndl-final-project-vm1 --zone us-central1-a` from the local machine.

## 2. Turn on swap (if not already on)

Check first:
```
swapon --show
```

If that prints nothing, turn swap on. If `/swapfile` already exists, only run `sudo swapon /swapfile`. Otherwise create it:

```
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

Confirm with `free -h` (Swap should show about 8 GB) and `swapon --show`.

## 3. Copy the best checkpoint to a simple name

The checkpoint's name contains `=` signs, and Hydra can't parse them in a command-line path. The copy has a plain name, with the same weights:

```
cp "logs/runs/tds_conv_ctc_2000hz/checkpoints/epoch=36-step=4440.ckpt" \
   logs/runs/tds_conv_ctc_2000hz/checkpoints/best.ckpt
```

## 4. Run the test only, from the checkpoint

This skips training and runs validation and the test on `best.ckpt`. Output goes to `logs/eval/`, so it doesn't mix with the training run:

```
python -m emg2qwerty.train user=single_user model=tds_conv_ctc sampling=hz2000 \
  trainer.accelerator=gpu trainer.devices=1 num_workers=1 \
  train=False checkpoint=$PWD/logs/runs/tds_conv_ctc_2000hz/checkpoints/best.ckpt \
  hydra.job.chdir=true hydra.run.dir=$PWD/logs/eval/tds_conv_ctc_2000hz \
  2>&1 | tee test_only.log
```

Wait for it to finish. Don't close the terminal while it runs.

## 5. Copy the results into the run folder and mark it finished

Run this only after step 4 finished without errors:

```
cp logs/eval/tds_conv_ctc_2000hz/results.json logs/runs/tds_conv_ctc_2000hz/
echo 0 > logs/runs/tds_conv_ctc_2000hz/status
```

- The `cp` puts the test results where the summary script looks for them.
- The `echo 0` changes the run's status from `137` to `0`, meaning finished successfully. Only run it after a successful test.

## 6. Check that it worked

Check the end of the test log. It should show a test table with `test/CER` and no `Traceback` or `Killed`:
```
tail -n 25 test_only.log
```

Check the results file. `test/CER` should have a number, and `trainable_params` should be about 5.3 million:
```
cat logs/runs/tds_conv_ctc_2000hz/results.json
```

Check the status (it should print `0`) and rebuild the summary table:
```
cat logs/runs/tds_conv_ctc_2000hz/status
python scripts/summarize.py
cat logs/runs/summary.md
```

The `tds_conv_ctc` row at 2000 Hz should show best train CER, best validation CER (about 23.2), test CER, parameter count, and status `0`.

## If something fails

- **Killed during step 4:** run `free -h` and `sudo dmesg | grep -i -E "killed process|out of memory" | tail -3`, and check that swap is on (step 2).
- **Traceback during step 4:** save the last 20 lines of `test_only.log` and check them before retrying.

## Notes for the report

- Training time: take it from the training portion of the run log, not from the `time` file, which includes the crashed test.
- GPU runs can differ in the last decimal places between runs. That's normal.
- Only the test numbers come from the recovery run. Training and validation numbers come from the original training run.
