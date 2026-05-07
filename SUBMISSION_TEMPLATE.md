# The Crossing Challenge: Submission Writeup

---

## Your final score

Dev composite score: **~0.6409** 

---

## Your approach, in one paragraph

We split the problem in two because trying to do it all in one model was a nightmare. For the 7% positive class imbalance (intent), we ditched neural nets and used CatBoost. Tree-based models just handle tabular imbalance way better natively, and by optimizing log-loss, CatBoost gave us calibrated probabilities without needing hacky stuff like SMOTE. For the trajectory, we used a BiGRU with a hardcoded "CumSum" velocity architecture. Instead of predicting raw coordinates (which makes the pedestrian "teleport"), the GRU only predicts the *change* in velocity. We then mathematically integrate that into positions using the exact frame-rate interval. This forced the network to obey Newtonian physics. Finally, to actually fit under the 2GB Docker constraint, we completely ripped PyTorch out of our inference code and rewrote the entire BiGRU forward pass from scratch using pure NumPy matrix multiplications. 

## What you tried that didn't work

We tried almost everything, and honestly got lost in the noise a few times. The major dead ends:
1. **Single-Model PyTorch network**: We spent days trying to force one PyTorch GRU to predict both intent (BCE) and trajectory (ADE) simultaneously. It fundamentally failed. The gradients fought each other; if an epoch got great BCE, the ADE was terrible, and vice versa. Splitting into CatBoost for Intent and GRU for Trajectory was what broke the bottleneck.
2. **Transformers and TCNs**: We assumed Transformers would be great for the tracklet sequence. They were overfitting trash on this dataset. Training BCE would drop to 0.06 while Dev BCE skyrocketed to 0.33. The models were just way too heavy for only 29k windows.
3. **Pure Residuals without Physics**: We tried predicting absolute coordinates directly. Every run was awful (ADE 0.75+). It proved that forcing a small network to implicitly learn physics doesn't work—you have to hardcode the Newtonian integration.

## Where AI tooling sped you up most

We exclusively used Gemini. We constantly had to jump between a strong college PC with a GPU and a MacBook(had to adjust when college was open). Gemini was a lifesaver for migrating and debugging the code across those setups. Where it really clutched up was the Docker optimization. Translating the PyTorch BiGRU weights into a mathematically identical, pure-NumPy script to beat the 2.0GB limit would have taken forever manually, but Gemini helped us iterate through the matrix math bugs super fast.

## Next experiments

Some ideas I left out:
1. **3D Ground Plane Projection (Extended Kalman Filter)**: We wanted to project the 2D bounding boxes into a top-down 3D bird's-eye view to track actual meters/second instead of pixels. We didn't do it because estimating camera intrinsics for random uncalibrated dashcam videos is incredibly noisy. Building a pseudo-camera calibration pipeline would have easily taken another week.
2. **Vision-Language Models (VLMs) on Raw Frames**: Instead of relying on abstract bounding boxes, we thought about feeding the actual video frames to a lightweight VLM to literally "read" the pedestrian's body language (e.g., looking at their head orientation). We abandoned this because the 2GB Docker limit and offline execution (`--network=none`) makes running a local VLM virtually impossible for this specific challenge.

## How to reproduce

```bash
git clone https://github.com/neofytr/crossing-challenge.git
cd crossing-challenge

# Set up environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt

# Download and prep raw data
mkdir -p data/raw
git clone --depth 1 https://github.com/ykotseruba/JAAD.git data/raw/JAAD
git clone --depth 1 https://github.com/aras62/PIE.git data/raw/PIE
cd data/raw/PIE/annotations && unzip annotations.zip && unzip annotations_vehicle.zip && cd ../../../..
python -c "import secrets; print(secrets.token_hex(16))" > .hash_salt

# Build base tracklets
python data/build_tracklets.py

# EDIT data/build_windows.py here: change STRIDE = 5 to STRIDE = 2
python data/build_windows.py

# Perform data surgery (corrects horizontal flip ego_yaw bugs and expands data)
python perform_surgery.py

# Train the CatBoost and PyTorch models
python train.py

# Export PyTorch weights to NumPy arrays for lightweight Docker inference
python export_weights.py

# Build the < 1.5 GB Docker image (reads requirements.txt, NOT requirements-train.txt)
docker build -t my-crossing-submission .

# Run local grader
docker run --rm -it -v $(pwd)/data:/app/data my-crossing-submission
```

## External data / pretrained weights

- We used the raw annotations from **JAAD** and **PIE** to regenerate our own expanded `train.parquet` dataset. 
- No external model checkpoints or pre-trained features were used.

---

_Total time spent on this challenge: ~30 hours._
