# Extend the Vertex AI pre-built XGBoost training container.
# This gives us Google-verified compatible versions of xgboost,
# scikit-learn, pandas, pyarrow, and all Google Cloud client
# libraries.  We add only the packages not included: shap,
# evidently, optuna, matplotlib, joblib, and the GCP clients used
# by the components.  Build + push this, then point components at it
# via TRAINING_IMAGE_URI so runs use pinned deps and skip per-step installs.
#
# Build context is `mlops/` (see build_images.sh, cloudbuild.yaml), so it lands
# at /app/mlops and /app is what belongs on PYTHONPATH.
FROM us-docker.pkg.dev/vertex-ai/training/xgboost-cpu.2-1:latest

RUN pip install --no-cache-dir --only-binary :all: --no-binary kfp-server-api \
    "numpy==1.26.4" \
    "shap==0.49.1" \
    "evidently==0.4.34" \
    "optuna==4.9.0" \
    "matplotlib==3.9.4" \
    "joblib==1.5.3" \
    "pyarrow==19.0.1" \
    "google-cloud-bigquery[pandas]==3.41.0" \
    "google-cloud-bigquery-storage==2.37.0" \
    "google-cloud-aiplatform==1.161.0" \
    "kfp==2.16.1"

# Bake the project source into the image so the thin @dsl.component wrappers can
# `import` their `run_*` helpers at runtime. KFP lightweight components only
# serialize the decorated function body, so shared module-level code must be
# present on PYTHONPATH inside the container.
#
# The whole package is copied under its own name: `import mlops.training...`
# needs the PARENT of `mlops` on the path, not `mlops` itself.
COPY . /app/mlops
ENV PYTHONPATH=/app
WORKDIR /app

# The missingness policy travels inside the package, which is where it is read
# from: mlops/data/config.py resolves it to mlops/artifacts/missingness_policy.csv.
# Every other file under artifacts/ is kept out of the build by .gcloudignore.
ENV HOME=/tmp
USER 1000

