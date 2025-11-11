import logging
import re
import random
import time
from concurrent.futures import Future
from typing import Any

import chz
import datasets
import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
from tinker_cookbook import checkpoint_utils, model_info, renderers
from tinker_cookbook.recipes.math_rl.math_env import extract_gsm8k_final_answer
from tinker_cookbook.recipes.math_rl.math_grading import extract_boxed, grade_answer
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)


@chz.chz
class Config:
    base_url: str | None = None
    log_path: str | None = None
    model_name: str = "meta-llama/Llama-3.1-8B"
    env: str = "gsm8k"  # Options: gsm8k, arith
    batch_size: int = 128
    group_size: int = 16
    learning_rate: float = 4e-5
    max_length: int = 32768
    lora_rank: int = 16
    save_every: int = 500
    max_tokens: int = 256
    num_epochs: int = 10
    # Arithmetic options
    arithmetic_max_operand_exp: int = 2  # max operand = 10**exp
    include_fewshot: bool = True
    # If True, use digit-wise reward for arithmetic
    arithmetic_digitwise_reward: bool = True


def get_reward(
    response: str,
    answer: str | None,
    question: str | None = None,
    task: str = "gsm8k",
    digitwise: bool = False,
) -> float:
    """Compute reward based on task type.

    - task == "gsm8k": evaluate with boxed final answer extraction + grading.
    - task == "arith": evaluate arithmetic answers; if digitwise is True,
      reward is ratio of correct digits (length mismatch => 0).
    """

    task = task.lower()

    if task == "gsm8k":
        # GSM8K-style grading (boxed numeric answers)
        if answer is not None:
            try:
                given_answer = extract_boxed(response)
                ground_truth = extract_gsm8k_final_answer(answer)
                return 1.0 if grade_answer(given_answer, ground_truth) else 0.0
            except ValueError:
                return 0.0
        return 0.0

    if task in {"arith", "arithmetic"}:
        # Determine ground-truth numeric answer
        gt_num: int | None = None
        if answer is not None:
            m_gt = re.search(r"-?\d+", str(answer))
            if m_gt is not None:
                try:
                    gt_num = int(m_gt.group(0))
                except ValueError:
                    gt_num = None

        if gt_num is None and question is not None:
            m_q = re.search(r"What\s+is\s+(\d+)\s*\+\s*(\d+)", question, flags=re.IGNORECASE)
            if m_q:
                try:
                    x = int(m_q.group(1))
                    y = int(m_q.group(2))
                    gt_num = x + y
                except ValueError:
                    gt_num = None

        # Extract predicted numeric answer: prefer boxed, else last integer in response
        pred_num: int | None = None
        try:
            boxed = extract_boxed(response)
            m_pred_box = re.search(r"-?\d+", boxed)
            if m_pred_box is not None:
                pred_num = int(m_pred_box.group(0))
        except ValueError:
            pass
        if pred_num is None:
            m_preds = list(re.finditer(r"-?\d+", response))
            if m_preds:
                try:
                    pred_num = int(m_preds[-1].group(0))
                except ValueError:
                    pred_num = None

        if pred_num is None or gt_num is None:
            return 0.0

        if not digitwise:
            return 1.0 if pred_num == gt_num else 0.0

        # Digit-wise reward: compare equal-length strings (no commas, no sign)
        pred_str = str(abs(pred_num))
        gt_str = str(abs(gt_num))
        if len(pred_str) != len(gt_str):
            return 0.0
        correct = sum(1 for a, b in zip(pred_str, gt_str) if a == b)
        return correct / len(gt_str) if gt_str else 0.0

    # Unknown task
    return 0.0


def main(config: Config):
    # Setup logging
    model_name_short = config.model_name.split("/")[-1]
    if getattr(config, "env", "gsm8k") == "arith":
        arith_suffix = f"-1e{config.arithmetic_max_operand_exp}-rep50-dig"
    else:
        arith_suffix = ""
    run_name = (
        f"{model_name_short}-r{config.lora_rank}-lr{config.learning_rate}-e{config.num_epochs}{arith_suffix}"
    )
    project_name = "gsm8k" if config.env == "gsm8k" else "arith"
    log_path = config.log_path or f"/usr/project/xtmp/sc829/tinker/{project_name}/{run_name}"

    ml_logger = ml_log.setup_logging(
        log_dir=log_path,
        wandb_project=project_name,
        wandb_name=run_name,
        config=config,
        do_configure_logging_module=True,
    )

    # Get tokenizer and renderer
    tokenizer = get_tokenizer(config.model_name)
    renderer_name = model_info.get_recommended_renderer_name(config.model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    logger.info(f"Using renderer: {renderer_name}")

    # Dataset and prompting setup
    if config.env == "gsm8k":
        logger.info("Loading GSM8K dataset...")
        dataset = datasets.load_dataset("openai/gsm8k", "main")
        assert isinstance(dataset, datasets.DatasetDict)
        train_dataset = dataset["train"]
        train_dataset = datasets.concatenate_datasets([train_dataset] * config.num_epochs)

        question_suffix = " Provide a numerical answer without units, written inside \\boxed{}."

        convo_prefix = [
            {
                "role": "user",
                "content": "How many r's are in strawberry?" + question_suffix,
            },
            {
                "role": "assistant",
                "content": "Let's spell the word out and number all the letters: 1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. We have r's at positions 3, 8, and 9. \\boxed{3}",
            },
        ]

        n_train_batches = len(train_dataset) // config.batch_size

        def get_batch_qa(batch_idx: int) -> tuple[list[str], list[str | None]]:
            batch_start = batch_idx * config.batch_size
            batch_end = min((batch_idx + 1) * config.batch_size, len(train_dataset))
            batch_rows = train_dataset.select(range(batch_start, batch_end))
            questions = [q + question_suffix for q in batch_rows["question"]]
            answers: list[str | None] = list(batch_rows["answer"])  # type: ignore
            return questions, answers

    elif config.env == "arith":
        logger.info("Using synthetic arithmetic questions (X + Y)")
        # Fewshot demonstration for arithmetic
        convo_prefix = (
            [
                {
                    "role": "user",
                    "content": "What is 4 + 5? Provide a numerical answer inside \\boxed{}.",
                },
                {
                    "role": "assistant",
                    "content": "Add the two numbers: 4 + 5 = 9. \\boxed{9}",
                },
            ]
            if config.include_fewshot
            else []
        )
        convo_prefix_v2 = (
            [
                {
                    "role": "user",
                    "content": "What is 449722 + 506002? Provide a numerical answer inside \\boxed{}.",
                },
                {
                    "role": "assistant",
                    "content": """To add 449,722 and 506,002, we can use column addition, aligning the numbers by their place value:
We start from the rightmost column (the ones place) and move left:
Ones place: 2 + 2 = 4
Tens place: 2 + 0 = 2
Hundreds place: 7 + 0 = 7
Thousands place: 9 + 6 = 15. We write down the 5 and carry over the 1 to the next column.
Ten thousands place: 4 + 0 + 1 (the carried-over 1) = 5
Hundred thousands place: 4 + 5 = 9
Combining these results, we get 955,724. \\boxed{955724}""",
                },
            ]
            if config.include_fewshot
            else []
        )
        question_suffix = " Provide a numerical answer inside \\boxed{}."
        question_suffix = ""
        n_train_batches = config.num_epochs

        def get_batch_qa(batch_idx: int) -> tuple[list[str], list[str | None]]:
            random.seed(batch_idx % 50)
            qs: list[str] = []
            ans: list[str] = []
            max_operand = 10 ** int(config.arithmetic_max_operand_exp)
            for _ in range(config.batch_size):
                x = random.randint(0, max_operand)
                y = random.randint(0, max_operand)
                qs.append(f"What is {x} + {y}?")
                ans.append(str(x + y))
            return qs, ans

    else:
        raise ValueError(f"Unknown env: {config.env}")

    # Setup training client
    service_client = tinker.ServiceClient(base_url=config.base_url)

    resume_info = checkpoint_utils.get_last_checkpoint(log_path)
    if resume_info:
        training_client = service_client.create_training_client_from_state(
            resume_info["state_path"]
        )
        start_batch = resume_info["batch"]
        logger.info(f"Resuming from batch {start_batch}")
    else:
        training_client = service_client.create_lora_training_client(
            base_model=config.model_name, rank=config.lora_rank
        )
        start_batch = 0

    sampling_params = tinker.types.SamplingParams(
        max_tokens=config.max_tokens,
        stop=renderer.get_stop_sequences(),
    )
    # Optimizer step
    adam_params = types.AdamParams(
        learning_rate=config.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8
    )

    logger.info(f"Training for {n_train_batches} batches")

    #  Main training loop
    for batch_idx in range(start_batch, n_train_batches):
        # Setup metrics for logging
        t_start = time.time()
        step = batch_idx
        metrics: dict[str, Any] = {
            "progress/batch": batch_idx,
            "optim/lr": config.learning_rate,
            "progress/done_frac": (batch_idx + 1) / n_train_batches,
        }
        # Collect a few sample I/O pairs to log each step (kept small)
        samples_to_log: list[dict[str, str | float]] = []
        max_samples_to_log = 5

        # Save checkpoint
        if step % config.save_every == 0 and step > 0:
            checkpoint_utils.save_checkpoint(
                training_client=training_client,
                name=f"{step:06d}",
                log_path=log_path,
                kind="state",
                loop_state={"batch": batch_idx},
            )

        # Get training batch and convert to datums online
        batch_questions, batch_answers = get_batch_qa(batch_idx)

        sampling_path = training_client.save_weights_for_sampler(name=f"{step:06d}").result().path
        sampling_client = service_client.create_sampling_client(model_path=sampling_path)
        # Set up sampling parameters

        training_datums: list[types.Datum] = []
        batch_rewards: list[float] = []
        batch_digitwise_rewards: list[float] = []
        batch_futures: list[list[Future[types.SampleResponse]]] = []
        batch_prompts: list[list[int]] = []
        for question in batch_questions:
            convo = [
                *convo_prefix,
                {"role": "user", "content": question + question_suffix},
            ]
            model_input = renderer.build_generation_prompt(convo)
            prompt_tokens = model_input.to_ints()

            # Generate response
            sample_futures: list[Future[types.SampleResponse]] = []
            for _ in range(config.group_size):
                sample_futures.append(
                    sampling_client.sample(
                        prompt=model_input,
                        num_samples=1,
                        sampling_params=sampling_params,
                    )
                )

            batch_futures.append(sample_futures)
            batch_prompts.append(prompt_tokens)

        for sample_futures, prompt_tokens, answer, question in zip(
            batch_futures, batch_prompts, batch_answers, batch_questions
        ):
            group_rewards: list[float] = []
            group_digitwise_rewards: list[float] = []
            group_tokens: list[list[int]] = []
            group_logprobs: list[list[float]] = []
            group_ob_lens: list[int] = []
            group_texts: list[str] = []
            for future in sample_futures:
                sample_result = future.result()
                sampled_tokens = sample_result.sequences[0].tokens
                sampled_logprobs = sample_result.sequences[0].logprobs
                assert sampled_logprobs is not None

                all_tokens = prompt_tokens + sampled_tokens
                group_tokens.append(all_tokens)
                group_ob_lens.append(len(prompt_tokens) - 1)
                group_logprobs.append(sampled_logprobs)

                parsed_message, _ = renderer.parse_response(sampled_tokens)
                response_text = parsed_message["content"]
                group_texts.append(response_text)
                reward = get_reward(
                    response_text,
                    answer,
                    question,
                    task=config.env,
                    digitwise=False
                )
                digitwise_reward = get_reward(
                    response_text,
                    answer,
                    question,
                    task=config.env,
                    digitwise=True
                )
                group_rewards.append(reward)
                group_digitwise_rewards.append(digitwise_reward)

            advantages = [
                reward - (sum(group_rewards) / len(group_rewards)) for reward in group_rewards
            ] if not config.arithmetic_digitwise_reward else [
                reward - (sum(group_digitwise_rewards) / len(group_digitwise_rewards)) for reward in group_digitwise_rewards
            ]
            batch_rewards.append(sum(group_rewards) / len(group_rewards))
            batch_digitwise_rewards.append(sum(group_digitwise_rewards) / len(group_digitwise_rewards))

            # check if all advantages are zero
            if all(advantage == 0.0 for advantage in advantages):
                # Skip question because all advantages are the same
                continue

            # Keep at most one representative sample per question for logging
            if len(samples_to_log) < max_samples_to_log and len(group_rewards) > 0:
                random_idx = random.randint(0, len(group_rewards) - 1)
                rep = {
                    "question": str(question),
                    "response": str(group_texts[random_idx]) if random_idx < len(group_texts) else "",
                    "reward": float(group_rewards[random_idx]),
                }
                if config.arithmetic_digitwise_reward:
                    rep["digitwise_reward"] = float(group_digitwise_rewards[random_idx])
                if answer is not None:
                    rep["answer"] = str(answer)
                samples_to_log.append(rep)

            for tokens, logprob, advantage, ob_len in zip(
                group_tokens, group_logprobs, advantages, group_ob_lens
            ):
                input_tokens = tokens[:-1]
                input_tokens = [int(token) for token in input_tokens]
                target_tokens = tokens[1:]
                all_logprobs = [0.0] * ob_len + logprob
                all_advantages = [0.0] * ob_len + [advantage] * (len(input_tokens) - ob_len)
                assert (
                    len(input_tokens)
                    == len(target_tokens)
                    == len(all_logprobs)
                    == len(all_advantages)
                ), (
                    f"len(input_tokens): {len(input_tokens)}, len(target_tokens): {len(target_tokens)}, len(all_logprobs): {len(all_logprobs)}, len(all_advantages): {len(all_advantages)}"
                )
                datum = types.Datum(
                    model_input=types.ModelInput.from_ints(tokens=input_tokens),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
                        "logprobs": TensorData.from_torch(torch.tensor(all_logprobs)),
                        "advantages": TensorData.from_torch(torch.tensor(all_advantages)),
                    },
                )
                training_datums.append(datum)

        # Training step
        fwd_bwd_future = training_client.forward_backward(
            training_datums, loss_fn="importance_sampling"
        )
        optim_step_future = training_client.optim_step(adam_params)
        _fwd_bwd_result = fwd_bwd_future.result()
        _optim_result = optim_step_future.result()

        # Log metrics[]
        metrics["time/total"] = time.time() - t_start
        metrics["reward/mean"] = sum(batch_rewards) / len(batch_rewards)
        if config.arithmetic_digitwise_reward:
            metrics["digitwise_reward/mean"] = sum(batch_digitwise_rewards) / len(batch_digitwise_rewards)

        ml_logger.log_metrics(metrics, step=batch_idx)

        # Log input-output pairs via W&B Table (if wandb run is active)
        if samples_to_log:
            try:
                import wandb  # type: ignore

                if getattr(wandb, "run", None) is not None:
                    columns = ["question", "response", "answer", "reward"]
                    table = wandb.Table(columns=columns)
                    for ex in samples_to_log:
                        table.add_data(
                            ex.get("question", ""),
                            ex.get("response", ""),
                            ex.get("answer", None),
                            ex.get("reward", 0.0),
                        )
                    # Log separately to avoid interfering with JSON logger serialization
                    wandb.log({"samples_table": table}, step=batch_idx)
            except Exception:
                # Silently skip table logging if wandb isn't available or any issue occurs
                pass

        # Save final checkpoint
    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name="final",
        log_path=log_path,
        kind="both",
        loop_state={"batch": n_train_batches},
    )
    ml_logger.close()
    logger.info("Training completed")


if __name__ == "__main__":
    chz.nested_entrypoint(main)
