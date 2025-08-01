"""
Configuration Definitions for Reinforcement Learning Training.

This module defines the configuration structure for the Reinforcement Learning (RL)
training pipeline using `dataclasses`. It provides a clear and hierarchical way to manage all parameters related to the training process,
including model settings, dataset configurations, and logging options.

The implementation supports:
    - Separate configurations for Teacher, Student, Judge, and Reward models.
    - Detailed vLLM settings for efficient inference.
    - LoRA configuration for parameter-efficient fine-tuning.
    - Granular control over the training loop (GRPO/PPO parameters).
    - Dialogue generation and prompt template management.
    - Integration with Weights & Biases for experiment tracking.

Key classes:
    - RLModelTrainingConfig: The main container for all configuration objects.
    - TeacherModelConfig, StudentModelConfig, JudgeModelConfig, RewardModelConfig: Model-specific settings.
    - TrainConfig: Parameters for the training algorithm and optimization.
    - GenerationConfig: Controls the dialogue generation process.
    - LoggingConfig: Settings for logging and model checkpointing.

Authors:
    - Sai Sandesh (saisandeshk@iisc.ac.in)

Versions:
    - 15-Jul-2025 (Version 1.0): Initial Implementation and documentation.
"""
# Imports 
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class LoraConfig:
    """Configuration for Low-Rank Adaptation (LoRA) settings.

    Attributes:
        enable: Whether to enable LoRA for fine-tuning.
        rank: The rank of the LoRA matrices.
        alpha: The alpha parameter for LoRA scaling, which weights the learned matrices.
        target_modules: Model layers to apply LoRA to (e.g., "all-linear").
        dropout: Dropout probability for LoRA layers.
        bias: Bias type for LoRA ('none', 'all', or 'lora_only').
    """

    # Whether to enable LoRA for fine-tuning.
    enable: bool = False
    # The rank of the LoRA matrices.
    rank: int = 16
    # The alpha parameter for LoRA scaling (scales the learned weights).
    alpha: float = 32
    # Model layers to apply LoRA to (e.g., 'all-linear').
    target_modules: Any = "all-linear"
    # Dropout probability for LoRA layers.
    dropout: float = 0.01
    # Bias type for LoRA ('none', 'all', or 'lora_only').
    bias: str = "none"


@dataclass
class ModelvLLMConfig:
    """Configuration for vLLM inference settings for a model.

    Attributes:
        temperature: Sampling temperature for generation. Higher values (e.g., 1.0) increase randomness,
                     while lower values make the output more deterministic.
        top_k: The number of highest probability vocabulary tokens to keep for top-k-filtering.
        top_p: The cumulative probability for nucleus sampling. Filters vocabulary to the smallest set of
               tokens whose cumulative probability exceeds top_p.
        max_length: Maximum sequence length (context + generation) for the model.
        max_num_seqs: Maximum number of sequences vLLM can process concurrently in a batch.
        gpu_memory_utilization: Fraction of GPU memory to be used by the vLLM instance.
        number_of_gpus_per_instance: Number of GPUs to use for a single vLLM instance (for tensor parallelism).
        max_number_of_instances: Maximum number of parallel vLLM instances. -1 means no limit.
        from_0: A custom flag, likely for internal versioning or logic branching.
        load_and_unload: If true, the model is loaded into VRAM only when needed and unloaded afterward to save memory.
        bits_and_bytes: Whether to use bitsandbytes for quantization (e.g., 4-bit or 8-bit).
        enable_sleep_mode: If true, allows the vLLM server to enter a sleep state to free up resources when idle.
        use_v0: A custom flag, likely for internal versioning or logic branching.
        enforce_eager: If true, forces vLLM to run in eager mode, which can be useful for debugging.
    """

    # Sampling temperature for generation. Higher values mean more randomness.
    temperature: float = 0.9
    # The number of highest probability vocabulary tokens to keep for top-k-filtering.
    top_k: int = 50
    # The cumulative probability for nucleus sampling.
    top_p: float = 1.0

    # Maximum sequence length for the model.
    max_length: int = 8192
    # Maximum number of sequences vLLM can process concurrently.
    max_num_seqs: int = 256

    # Fraction of GPU memory to be used by the vLLM instance.
    gpu_memory_utilization: float = 0.5
    # Number of GPUs to use for a single vLLM instance (for tensor parallelism).
    number_of_gpus_per_instance: int = 4
    # Maximum number of parallel vLLM instances. -1 means no limit.
    max_number_of_instances: int = -1
    # A custom flag, likely for internal versioning or logic branching.
    from_0: bool = True

    # If true, the model is loaded into VRAM only when needed and unloaded afterward.
    load_and_unload: bool = True

    # Whether to use bitsandbytes for quantization.
    bits_and_bytes: bool = False
    # If true, allows the vLLM server to enter a sleep state to free up resources when idle.
    enable_sleep_mode: bool = True
    # A custom flag, likely for internal versioning or logic branching.
    use_v0: bool = True
    # If true, forces vLLM to run in eager mode, which can be useful for debugging.
    enforce_eager: bool = False


@dataclass
class TeacherModelConfig:
    """Configuration for the Teacher model, which generates reference solutions or acts as a guide.

    Attributes:
        model_name_or_path: Hugging Face model identifier or local path for the teacher model.
        vllm: vLLM inference settings for the teacher model.
        lora: LoRA configuration for the teacher model.
    """

    # Hugging Face model identifier or local path for the teacher model.
    model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct"
    # vLLM inference settings for the teacher model.
    vllm: ModelvLLMConfig = field(default_factory=ModelvLLMConfig)
    # LoRA configuration for the teacher model.
    lora: LoraConfig = field(default_factory=LoraConfig)
    use_openrouter: bool = False
    use_gemini: bool = False


@dataclass
class StudentModelConfig:
    """Configuration for the Student model (the policy model being trained).

    Attributes:
        model_name_or_path: Hugging Face model identifier or local path for the student model.
        vllm: vLLM inference settings for the student model.
    """

    # Hugging Face model identifier or local path for the student model.
    model_name_or_path: str = "neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8"
    # vLLM inference settings for the student model.
    vllm: ModelvLLMConfig = field(default_factory=ModelvLLMConfig)
    use_openrouter: bool = False
    use_gemini: bool = False


@dataclass
class JudgeModelConfig:
    """Configuration for the Judge model, which evaluates the quality of generated dialogues.

    Attributes:
        model_name_or_path: Hugging Face model identifier or local path for the judge model.
        vllm: vLLM inference settings for the judge model.
    """

    # Hugging Face model identifier or local path for the judge model.
    model_name_or_path: str = "Qwen/Qwen2.5-14B-Instruct-AWQ"
    # vLLM inference settings for the judge model.
    vllm: ModelvLLMConfig = field(default_factory=ModelvLLMConfig)
    use_openrouter: bool = False
    use_gemini: bool = False


@dataclass
class RewardModelConfig:
    """Configuration for the Reward model, which provides a scalar reward signal.

    Attributes:
        model_name_or_path: Hugging Face model identifier or local path for the reward model.
                            Can be set to "Answer" for a non-neural, rule-based reward.
        vllm: vLLM inference settings for the reward model.
    """

    # Hugging Face model identifier or local path for the reward model.
    model_name_or_path: str = "Qwen/Qwen2.5-Math-RM-72B"
    # vLLM inference settings for the reward model.
    vllm: ModelvLLMConfig = field(default_factory=ModelvLLMConfig)


@dataclass
class GenerationConfig:
    """Configuration for the dialogue generation process.

    This class defines parameters for generating conversations, including prompt paths,
    turn limits, token limits, and special behaviors like using <think> tags.

    Attributes:
        student_personas_prompts_paths: Paths to prompt templates for different student personas.
        judges_rules_prompts_paths: Paths to prompt templates defining the rules for judges.
        student_initial_attempt_prompt_path: Path to the prompt for the student's first attempt.
        student_final_prompt_path: Path to the prompt for the student's final solution.
        teacher_prompt_path: Path to the main prompt for the teacher model.
        initial_attempt_wrapper_prompt_path: Path to a wrapper prompt for the initial attempt.
        student_attempt_prompt_path: Path to the prompt for subsequent student attempts.
        max_turns: Maximum number of turns in a single conversation.
        max_tokens_in_conversation: The overall token limit for a full conversation history.
        max_tokens_per_turn: The maximum number of tokens to generate in a single model turn.
        max_tokens_per_student_attempt: The token limit for a student's solution attempt.
        max_tokens_per_judge_attempt: The token limit for a judge's evaluation.
        tokenizer_to_use: The Hugging Face identifier for the tokenizer to be used for all models.
        number_student_attempts: Number of solution attempts the student model generates for evaluation.
        number_judge_attempts: Number of times a judge evaluates a conversation turn.
        ignore_rejected_judge: If true, dialogues rejected by a judge are excluded from training.
        forced_conversation_type: Can force a specific conversation type, like 'guided' or 'attempt'.
        use_thinking: Whether to use <think> tags in the prompts.
        force_thinking: Whether to force the model to generate <think> tags at the start of its turn.
        extra_penalty_for_rejected_judges: A penalty applied to the reward if a judge rejects a turn.
        server_port: The port for the vLLM server.
        use_experimental_shared_memory: If true, use shared memory for passing weights to vLLM, reducing GPU overhead.
        student_names: A list of names to randomly assign to the student persona.
    """

    # Paths to prompt templates for different student personas.
    student_personas_prompts_paths: Dict[str, str] = field(
        default_factory=lambda: {
            "simple_student": "prompt_templates/personas/student.txt",
        }
    )

    # Paths to prompt templates defining the rules for judges.
    judges_rules_prompts_paths: Dict[str, str] = field(
        default_factory=lambda: {
            "does_not_leak_answer": "prompt_templates/judges/does_not_leak_answer.txt",
            "follows_pedagogical_values": "prompt_templates/judges/follows_pedagogical_values.txt",
        }
    )

    # Path to the prompt for the student's first attempt.
    student_initial_attempt_prompt_path: str = (
        "prompt_templates/student_initial_attempt_prompt.txt"
    )
    # Path to the prompt for the student's final solution.
    student_final_prompt_path: str = "prompt_templates/student_final_prompt.txt"
    # Path to the main prompt for the teacher model.
    teacher_prompt_path: str = "prompt_templates/teacher_prompt.txt"
    # Path to a wrapper prompt for the initial attempt.
    initial_attempt_wrapper_prompt_path: str = (
        "prompt_templates/initial_attempt_wrapper_prompt.txt"
    )
    # Path to the prompt for subsequent student attempts.
    student_attempt_prompt_path: str = "prompt_templates/student_attempt_prompt.txt"

    # Maximum number of turns in a single conversation.
    max_turns: int = 15  # Will actually be 16 turns.
    # The overall token limit for a full conversation history.
    max_tokens_in_conversation: int = 8192
    # The maximum number of tokens to generate in a single model turn.
    max_tokens_per_turn: int = 1024
    # The token limit for a student's solution attempt.
    max_tokens_per_student_attempt: int = 3900  # A small buffer for the reward model.
    # The token limit for a judge's evaluation.
    max_tokens_per_judge_attempt: int = 2048
    # The Hugging Face identifier for the tokenizer to be used for all models.
    tokenizer_to_use: str = "Qwen/Qwen2.5-7B-Instruct"

    # Number of solution attempts the student model generates for evaluation.
    number_student_attempts: int = 8
    # Number of times a judge evaluates a conversation turn.
    number_judge_attempts: int = 2
    # If true, dialogues rejected by a judge are excluded from training.
    ignore_rejected_judge: bool = False  # We do not ignore rejected judge attempts.
    # Can force a specific conversation type, like 'guided' or 'attempt'.
    forced_conversation_type: Optional[str] = None  # 'guided' or 'attempt
    # Whether to use <think> tags in the prompts.
    use_thinking: bool = False
    # Whether to force the model to generate <think> tags at the start of its turn.
    force_thinking: bool = False

    # A penalty applied to the reward if a judge rejects a turn.
    extra_penalty_for_rejected_judges: float = 0.25

    # The port for the vLLM server.
    server_port: int = 8005
    # If true, use shared memory for passing weights to vLLM, reducing GPU overhead.
    use_experimental_shared_memory: bool = False

    # A list of names to randomly assign to the student persona.
    student_names: list[str | None] = field(
        default_factory=lambda: [
            "Eren",
            "Mikasa",
            "Armin",
            "Hange",
            "Levi",
            "Erwin",
            "Gintoki",
            "Kagura",
            None,
        ]
    )


@dataclass
class Dataset:
    """Represents a single dataset to be used for training.

    Attributes:
        name_or_path: The Hugging Face Hub name or a local path to the dataset.
        split: The dataset split to use (e.g., "train", "test").
        ratio: The proportion of this dataset to use in a mixed dataset setting.
    """

    # The Hugging Face Hub name or a local path to the dataset.
    name_or_path: str = "rd211/Big-Math-RL-Verified-Filtered" # Sandesh-Zenteiq/Big-Math-RL_Tutor
    # The dataset split to use (e.g., "train", "test").
    split: str = "train"
    # The proportion of this dataset to use in a mixed dataset setting.
    ratio: float = 1.0


@dataclass
class DatasetConfig:
    """Configuration for loading and processing datasets.

    Attributes:
        train_datasets: A list of `Dataset` objects to be used for training.
        max_train_examples: The maximum number of training examples to use. -1 means use all.
    """

    # A list of `Dataset` objects to be used for training.
    train_datasets: list[Dataset] = field(default_factory=lambda: [Dataset()])
    # The maximum number of training examples to use. -1 means use all.
    max_train_examples: int = -1


@dataclass
class TrainConfig:
    """Configuration for the training loop and optimization.

    Attributes:
        gradient_checkpointing: Whether to use gradient checkpointing to save memory.
        num_samples_per_problem: Number of candidate solutions generated per problem for training.
        number_of_problems_per_batch: Number of distinct problems to process in a single batch.
        per_device_train_batch_size: The batch size for training on each individual GPU.
        lr_scheduler_type: The type of learning rate scheduler to use (e.g., "constant", "cosine").
        optimizer: The optimizer to use (e.g., "paged_adamw_8bit").
        epochs: The total number of training epochs.
        max_steps: The total number of training steps to perform. Overrides `epochs`.
        deepspeed_config_path: Path to the DeepSpeed configuration file, if used.
        beta: The KL-divergence coefficient in the GRPO/PPO loss, regularizing the policy.
        learning_rate: The initial learning rate for the optimizer.
        mu: The number of optimization iterations per batch in the GRPO algorithm.
        epsilon: The clipping parameter for the GRPO/PPO loss.
        batch_size_ref_model: Batch size for computing logits with the reference model.
        save_policy_to_disk_every_n: Frequency (in steps) for saving the policy model to disk.
    """

    # Whether to use gradient checkpointing to save memory.
    gradient_checkpointing: bool = True

    # Number of candidate solutions generated per problem for training.
    num_samples_per_problem: int = 8
    # Number of distinct problems to process in a single batch.
    number_of_problems_per_batch: int = 16
    # The batch size for training on each individual GPU.
    per_device_train_batch_size: int = 2

    # The type of learning rate scheduler to use (e.g., "constant", "cosine").
    lr_scheduler_type: str = "constant"
    # The optimizer to use (e.g., "paged_adamw_8bit").
    optimizer: str = "paged_adamw_8bit"

    # The total number of training epochs.
    epochs: int = 1
    # The total number of training steps to perform. Overrides `epochs`.
    max_steps: int = -1
    # Path to the DeepSpeed configuration file, if used.
    deepspeed_config_path: Optional[str] = None

    # The KL-divergence coefficient in the GRPO/PPO loss, regularizing the policy.
    beta: float = 0.001
    # The initial learning rate for the optimizer.
    learning_rate: float = 5e-7

    # The number of optimization iterations per batch in the GRPO algorithm.
    mu: int = 2
    # The clipping parameter for the GRPO/PPO loss.
    epsilon: float = 0.2

    # Batch size for computing logits with the reference model.
    batch_size_ref_model: int = 4
    # Frequency (in steps) for saving the policy model to disk.
    save_policy_to_disk_every_n: int = 1


@dataclass
class HuggingFaceConfig:
    """Configuration for Hugging Face Hub integration.

    Attributes:
        name: The name of the repository on the Hugging Face Hub to push the model to.
        push_to_hub: If true, the trained model will be pushed to the Hub after training.
    """

    # The name of the repository on the Hugging Face Hub to push the model to.
    name: str = "<model_name>"
    # If true, the trained model will be pushed to the Hub after training.
    push_to_hub: bool = False


@dataclass
class LoggingConfig:
    """Configuration for logging and model checkpointing.

    Attributes:
        wandb: If true, enables logging to Weights & Biases.
        wandb_project: The W&B project name for this training run.
        wandb_run_name: A specific name for this run on W&B.
        wandb_entity: The W&B entity (username or team) to log to.
        run_group: A group name to organize runs on W&B.
        wandb_tags: A list of tags to associate with the W&B run.
        save_dir: The directory where model checkpoints will be saved.
        save_steps: The frequency (in training steps) at which to save checkpoints.
    """

    # If true, enables logging to Weights & Biases.
    wandb: bool = False
    # The W&B project name for this training run.
    wandb_project: str = "train_rl"
    # A specific name for this run on W&B.
    wandb_run_name: str = "MathTutor-7B"
    # The W&B entity (username or team) to log to.
    wandb_entity: Optional[str] = None
    # A group name to organize runs on W&B.
    run_group: str = "7b"
    # A list of tags to associate with the W&B run.
    wandb_tags: list[str] = field(default_factory=list)
    # The directory where model checkpoints will be saved.
    save_dir: str = "checkpoints"
    # The frequency (in training steps) at which to save checkpoints.
    save_steps: int = 100


@dataclass
class RLModelTrainingConfig:
    """Main configuration class for the RL training pipeline.

    This class aggregates all other configuration objects into a single, unified
    structure that can be easily managed and passed throughout the training script.

    Attributes:
        train: Configuration for the training loop and optimization.
        teacher_model: Configuration for the teacher model.
        student_model: Configuration for the student (policy) model.
        judge_model: Configuration for the judge model.
        reward_model: Configuration for the reward model.
        dataset: Configuration for loading and processing datasets.
        huggingface: Configuration for Hugging Face Hub integration.
        logging: Configuration for logging and checkpointing.
        generation: Configuration for the dialogue generation process.
        skip_first_samples: Number of initial samples to skip from the dataset.
        seed: The random seed for reproducibility.
    """

    # Configuration for the training loop and optimization.
    train: TrainConfig = field(default_factory=TrainConfig)

    # Configuration for the teacher model.
    teacher_model: TeacherModelConfig = field(default_factory=TeacherModelConfig)
    # Configuration for the student (policy) model.
    student_model: StudentModelConfig = field(default_factory=StudentModelConfig)
    # Configuration for the judge model.
    judge_model: JudgeModelConfig = field(default_factory=JudgeModelConfig)
    # Configuration for the reward model.
    reward_model: RewardModelConfig = field(default_factory=RewardModelConfig)

    # Configuration for loading and processing datasets.
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    # Configuration for Hugging Face Hub integration.
    huggingface: HuggingFaceConfig = field(default_factory=HuggingFaceConfig)
    # Configuration for logging and checkpointing.
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    # Configuration for the dialogue generation process.
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    # Number of initial samples to skip from the dataset.
    skip_first_samples: int = 0

    # The random seed for reproducibility.
    seed: int = 42