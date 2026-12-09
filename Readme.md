# Operating Instructions

1. **Configure the Python environment**

   In PyCharm, select a Python interpreter with `PyTorch`, `NumPy`, and `Matplotlib` installed. For GPU execution, use a CUDA-enabled PyTorch installation.

2. **Open a case directory**

   Open the subdirectory for the single circular cylinder, square cylinder, or two-cylinder case. Configure, train, and save results for each case independently.

3. **Configure a new training run**

   Open the case's `params.py` and set:

   ```python
   FIV_RESUME_CHECKPOINT = None
   ```

   In `FIV_CONFIG`, configure the physical cases, time step, number of time steps, maximum iterations per step, and statistics start time. For the single circular cylinder, set the target reduced velocities in `reduced_velocities`. For the square cylinder and two-cylinder cases, define the support stiffness cases in `stiffness_nd`.

4. **Start training**

   Right-click the case's `train_fiv.py` and select **Run**. Leave **Parameters** empty in the run configuration.

   Note the directory printed after `Output:` in the console. Checkpoints and results are saved in that directory.

5. **Resume an interrupted run**

   In `params.py`, specify the checkpoint path and the maximum number of iterations per resumed time step:

   ```python
   FIV_RESUME_CHECKPOINT = "runs/your_run_directory/checkpoint.pt"
   FIV_RESUME_ITERATIONS = 3500
   ```

   Replace the example path with the checkpoint path from the actual result directory. Save the file and run `train_fiv.py` again. To start a new training run, reset `FIV_RESUME_CHECKPOINT` to `None`.

6. **Predict unseen cases**

   Open the case's `predict_unseen.py`, specify the source training checkpoint, and configure the unseen cases. For example:

   ```python
   PREDICT_CHECKPOINT = "runs/your_run_directory/checkpoint.pt"
   PREDICT_UR = [5.5, 6.5, 7.5]
   PREDICT_MODE = "online_corrected"
   ```

   Replace the example path with the actual training checkpoint path and confirm that the target cases were not included in the source training. Adjust `PREDICT_TIMES` as needed, then right-click and run `predict_unseen.py`.

   To freeze the network weights, set:

   ```python
   PREDICT_MODE = "frozen_corrected"
   ```

7. **Inspect the results**

   Open the result directory printed in the console and inspect:

   - `response.csv`: displacement, velocity, acceleration, and fluid-force histories.
   - `summary.csv`: amplitude, frequency, and force statistics.
   - `field_*.npz`: flow fields and structural states.
   - PNG images: response histories, trajectories, and vorticity plots.
   - `status.json`: completion status or the reason the run stopped.
   - `unseen_summary.csv` in the prediction output root: summary of unseen-case predictions.
