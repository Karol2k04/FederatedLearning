# Federated Learning for Heart Disease Prediction

  Four hospitals train a common heart disease model **without sharing patient data**. Each hospital runs in its own Docker container and sends only
  feature sums, trained models (or their weights) and metrics to a central server.

  The project compares three ways of learning:

  - **Local**: every hospital trains only on its own patients
  - **Centralized**: data from all hospitals is pooled in one place
  - **Federated**: data stays in the hospitals, only models are shared

  ## How it works

  ```mermaid
  flowchart TB
      S["FL server (FastAPI)<br/>no access to patient data"]
      A["Hospital A"] <-->|models, metrics| S
      B["Hospital B"] <-->|models, metrics| S
      C["Hospital C"] <-->|models, metrics| S
      D["Hospital D"] <-->|models, metrics| S
  ```

  Hospitals ask the server for tasks, so the server never connects to a hospital.

  | Model | Federated method | Rounds |
  |---|---|---|
  | Random forest | Trees from all hospitals are merged into one forest (4 × 100 trees) | 1 |
  | Logistic regression | FedAvg, 10 local steps per round | 100 |
  | Neural network (16 hidden neurons) | FedAvg, 10 local epochs per round | 100 |

  For logistic regression and the neural network, the server first calculates a common mean and standard deviation from the sums sent by the
  hospitals.

  ## Dataset

  [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease): 13 features and a binary target (healthy / sick).

  | Hospital | Source | Patients | Healthy | Sick |
  |---|---|---|---|---|
  | A | Switzerland | 123 | 8 | 115 |
  | B | Cleveland | 282 | 157 | 125 |
  | C | Hungary | 294 | 188 | 106 |
  | D | Long Beach VA | 200 | 51 | 149 |

  Damaged records are skipped, and the number of rejected records with the reason is printed. Each hospital is split into 75% training and 25% test patients.

  ## Results

  Test set, all 226 test patients:

  | Model | Method | Accuracy | ROC AUC* | F1 | Sensitivity |
  |---|---|---|---|---|---|
  | Random forest | Local | 0.805 | 0.788 | 0.824 | 0.831 |
  | | Centralized | **0.836** | 0.789 | **0.853** | 0.863 |
  | | Federated | 0.796 | **0.794** | 0.830 | **0.903** |
  | Logistic regression | Local | 0.779 | 0.768 | 0.797 | 0.790 |
  | | Centralized | 0.819 | 0.782 | 0.835 | 0.839 |
  | | Federated | 0.832 | 0.786 | 0.849 | 0.863 |
  | Neural network | Local | 0.792 | 0.712 | 0.814 | 0.831 |
  | | Centralized | 0.783 | 0.730 | 0.811 | 0.847 |
  | | Federated | 0.761 | 0.739 | 0.780 | 0.774 |

  \* Average of the hospital AUCs, weighted by the number of patients.


  ## Getting started

  You need [Docker](https://www.docker.com/) with Docker Compose. The commands below use PowerShell.

  ```powershell
  git clone https://github.com/Karol2k04/FederatedLearning.git
  cd FederatedLearning
  git checkout platform
  ```

  ### Federated learning

  ```powershell
  $env:FL_MODEL = "logreg"   # rf (default), logreg or mlp
  docker compose --profile fl up --build
  ```

  While it is running, you can check the progress at http://localhost:8000/fl/status.

  ### Platform with a user interface

  Every panel needs a password. Copy the example file and set your own passwords in `.env`:

  ```powershell
  Copy-Item .env.example .env
  docker compose --profile platform up -d --build
  ```

  | Panel | Address | User |
  |---|---|---|
  | Administrator | http://localhost:8000 | `admin` |
  | Hospitals A-D | http://localhost:8001 - http://localhost:8004 | `hospital-a` - `hospital-d` |

  ### System tests

  The tests T1-T17 from the thesis are in `tests/run_tests.py`. Docker has to be running, and Python is needed without any additional libraries:

  ```powershell
  python tests/run_tests.py          # all tests, a few minutes
  python tests/run_tests.py T8 T14   # only selected tests
  ```

  Tests that belong together (for example T4-T6) always run together. The script starts its own copy of the platform on ports 18000-18004 with random passwords and removes it at the end, so the data of the normal platform is not changed. Every result is shown as `OK` or `FAIL`.

  ### Other experiments

  | Experiment | Command |
  |---|---|
  | Local and centralized learning | `docker compose --profile baseline up --build` |
  | Leave one hospital out, centralized | `docker compose --profile loho up --build` |
  | Leave one hospital out, federated | `.\run_loho.ps1` |
  | 5-fold cross-validation, federated | `.\run_kfold.ps1` |
  | Non-IID data | `docker compose --profile noniid up --build` |

  Results are saved in `results/`. Each federated run gets its own folder in `results/fl/`.

  ### Plots

  Plots are created outside Docker, after all the experiments are finished (including a federated run for each of the three models):

  ```powershell
  pip install numpy matplotlib
  python plot_results.py
  ```

  ## Project structure

  ```text
  ├── data/                       # one folder per hospital
  ├── results/                    # metrics, models and plots
  ├── prepare_data.py             # reading and splitting the data
  ├── models.py                   # the three models
  ├── metrics.py                  # evaluation metrics
  ├── train_local.py              # local learning
  ├── train_central.py            # centralized learning
  ├── federated.py                # federated learning calculations
  ├── fl_server.py                # federated learning server
  ├── fl_hospital.py              # federated learning client (hospital)
  ├── leave_one_hospital_out.py   # centralized leave-one-hospital-out
  ├── non_iid.py                  # non-IID experiment
  ├── plot_results.py             # plots
  ├── platform/                   # platform with a user interface
  ├── tests/                      # system tests of the platform
  ├── run_kfold.ps1               # federated 5-fold cross-validation
  ├── run_loho.ps1                # federated leave-one-hospital-out
  ├── docker-compose.yaml
  ├── Dockerfile
  └── requirements.txt
  ```

  ## Tech stack

  Python 3.13, scikit-learn, NumPy, pandas, FastAPI, Uvicorn, Matplotlib, Docker Compose

  ## Data source

  Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C52P4X
