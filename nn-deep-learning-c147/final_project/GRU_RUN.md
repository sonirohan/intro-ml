# GRU (2000 Hz) run: steps

Run everything on the VM, from the `final_project` folder, unless a step says otherwise.

The baseline (TDS, 2000 Hz) is done: best train CER 21.4, best validation CER 23.2, test CER 23.5. See `BASELINE_RUN.md`.

## Files to review before running

- `config/model/gru_ctc.yaml`: GRU settings (hidden size 320, 2 layers, same front end as TDS).
- `emg2qwerty/modules.py`: `BiGRUEncoder`.
- `emg2qwerty/lightning.py`: `GRUCTCModule`, and the test loader change (`num_workers=0`).
- `scripts/run_gru.sh`: the command you run.
- `scripts/run_common.sh`: handles `EPOCHS`, workers, and the status and time files.
- `config/sampling/hz2000.yaml`: the 2000 Hz settings the GRU uses.

## 0. Stop the shutdown watcher from the baseline, if it's still running

```
pkill -f "[u]ntil \["
sudo shutdown -c
```

## 1. Connect and go to the project

```
ssh nndl-final-project-vm1.us-central1-a.c247a-final-project-516401
cd ~/intro-ml
git status
git pull
cd nn-deep-learning-c147/final_project
conda activate emg
```

`git status` should be clean. If it isn't, stop and check what it lists before pulling.

## 2. Check swap is on

```
swapon --show
```

If it prints nothing, turn swap on. If `/swapfile` already exists, run `sudo swapon /swapfile`. Otherwise create it:

```
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

## 3. Remove the smoke-test leftover

The GRU smoke-test folder would show up in the summary with meaningless numbers:

```
rm -rf logs/runs/gru_ctc_250hz
```

Also make sure no run is still using the GPU:
```
nvidia-smi
```

## 4. Start the GRU run in tmux

```
tmux new -s gru
EPOCHS=40 bash scripts/run_gru.sh 2000
```

Detach with Ctrl+B, then D. The run keeps going if you disconnect. Output goes to `logs/runs/gru_ctc_2000hz/`.

Optional: check the first epoch's speed by attaching (`tmux attach -t gru`) before you leave it unattended.

## 5. Shutdown watcher (optional)

Only set this up if you won't be checking the VM. The watcher shuts the VM down about two minutes after the run's `time` file is written. That file is written even if the run crashes, so the VM can shut down after a failed run too. Check the run before you leave it. The 4-hour backstop only applies if you use the commands below:

```
cd ~/intro-ml/nn-deep-learning-c147/final_project
sudo shutdown -h +240
nohup bash -c 'until [ -f logs/runs/gru_ctc_2000hz/time ]; do sleep 60; done; sleep 120; sudo shutdown -h now' > /dev/null 2>&1 &
```

Run `sudo -n true` first. If it asks for a password, the background shutdown won't work.

## 6. Check the run

```
tmux attach -t gru
tail -n 5 logs/runs/gru_ctc_2000hz/run.log
```

## 7. Check the results once it's finished

```
cat logs/runs/gru_ctc_2000hz/status
cat logs/runs/gru_ctc_2000hz/results.json
python scripts/summarize.py
cat logs/runs/summary.md
```

- `status` should print `0`.
- `results.json` should have a `test/CER` value.
- The `gru_ctc` row at 2000 Hz in `summary.md` should show best train CER, best validation CER, test CER, parameters, and time.
- The plots are in `logs/runs/gru_ctc_2000hz/loss.png` and `logs/runs/loss_comparison.png`.

## If the test is killed again (status 137)

Training finished and the best checkpoint is saved, so run the test alone, as in `BASELINE_RUN.md`.

1. Find the checkpoint:
   ```
   ls -l logs/runs/gru_ctc_2000hz/checkpoints/
   ```
2. Copy the best one (not `last.ckpt`) to `best.ckpt`. Replace the file name:
   ```
   cp "logs/runs/gru_ctc_2000hz/checkpoints/<file name>.ckpt" logs/runs/gru_ctc_2000hz/checkpoints/best.ckpt
   ```
3. Run the test only:
   ```
   python -m emg2qwerty.train user=single_user model=gru_ctc sampling=hz2000 \
     trainer.accelerator=gpu trainer.devices=1 num_workers=1 \
     train=False checkpoint=$PWD/logs/runs/gru_ctc_2000hz/checkpoints/best.ckpt \
     hydra.job.chdir=true hydra.run.dir=$PWD/logs/eval/gru_ctc_2000hz \
     2>&1 | tee test_only_gru.log
   ```
4. If it finishes, copy the results and mark the run finished:
   ```
   cp logs/eval/gru_ctc_2000hz/results.json logs/runs/gru_ctc_2000hz/
   echo 0 > logs/runs/gru_ctc_2000hz/status
   ```

Make sure swap is on (step 2) before the test.

## Notes

- Compare the GRU's parameter count with the baseline's (5.3 million). The GRU was sized to be close, but the summary shows the actual number.
- Keep the same 40 epochs as the baseline, so the comparison is fair.
