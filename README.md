# MentorX - Mentor model training

## 🧠 Core logic

The reinforcement learning loop is implemented in [`src/classroom.py`](src/classroom.py), which simulates a multi-turn dialog between:

- **Tutor (LLM under training)**
- **Student (frozen LLM)**
- **Judges (for leakage/helpfulness evaluation)**
- **Reward calculator (post-dialog solve rate & pedagogy)**

Each conversation follows a state machine:

```

START → TEACHER_TURN → STUDENT_TURN → TEACHER_TURN → ... → JUDGE_TURN → GENERATE_SOLUTION → REWARD_TURN → END

````

- The loop alternates between **tutor and student turns**
- **Student turns are masked** during loss calculation
- **Only the tutor model is updated** using GRPO
- **Conversations are processed in large batches**
- **Model weights are dynamically loaded/unloaded** across states to conserve memory

---

## 🚀 Quick start

```bash
# 1) create a clean environment
conda create -n Mentor python=3.11
conda activate Mentor

# 2) install core dependencies
pip install uv
uv pip install -r requirements.txt          # trl, vllm, ...

# 3) add your keys
nano .env
````

Install torch for your CUDA version from https://pytorch.org/get-started/locally/

---

## 🧪 Environment variables

| Variable             | Purpose                             |
| -------------------- | ----------------------------------- |
| `HF_TOKEN`           | Pull/push models from 🤗 Hub        |
| `WANDB_API_KEY`      | Weights & Biases logging (optional) |

---

## 🎓 Training

### Pedagogical Reinforcement Learning 

```bash
./start_rl_training.sh \
  --config_file config/deepspeed/zero3_4GPU.yaml \
  --num_processes 4 \
  --config-name 7b.yaml
```

(for Quick testing):
```bash
./start_rl_training.sh \
  --config_file config/deepspeed/zero3_4GPU.yaml \
  --num_processes 4 \
  --config-name 0.5b.yaml
```

For SFT:

```bash
accelerate launch \
  --config_file config/deepspeed/zero2_4GPU.yaml \
  train_sft.py --config-name 7b.yaml
```

Check logs in the vllm_server.log

#### 🧩 Hard Pedagogy Mode

Use the `generation.ignore_rejected_judge` flag:

| Flag                          | Reward behavior                                             |
| ----------------------------- | ----------------------------------------------------------- |
| `ignore_rejected_judge=true`  | **Default**: Apply a relative penalty `−λ` if rejected         |
| `ignore_rejected_judge=false` | **Hard**: Override total reward with fixed `−λ` if rejected |

🎛 Other common CLI knobs:

| Flag                                                   | Description                                     |
| ------------------------------------------------------ | ----------------------------------------------- |
| `generation.extra_penalty_for_rejected_judges`         | λ — penalty magnitude                           |
| `generation.number_judge_attempts=0`                   | λ = 0 (no pedagogy constraint)                  |
| `generation.use_thinking=true` / `force_thinking=true` | Enable hidden `<think>` tags for tutor planning |

### Detailed information about script's can be found in their respective files

To test the model, 
Please run interact.py (make sure to join the Zenteiq Organization or send an request access)
---
