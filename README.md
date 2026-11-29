# Improving AI-Generated Programming Hints Through Context-Aware Feedback

## Research Question

Does incorporating a student's observed errors, questions, and previous programming attempts improve the quality of AI-generated programming hints compared to standard prompting that provides only the programming problem and incorrect code?

## Project Overview

This project investigates the effectiveness of context-aware prompting in generating targeted and educationally useful programming hints using a pretrained large language model (LLM).

Two hint-generation approaches were implemented and compared:

- **Baseline prompting:** Provides the programming problem and the student's incorrect code.
- **Context-aware prompting:** Provides the programming problem, incorrect code, student question, observed errors, and previous programming attempts.

Both approaches instruct the model to provide actionable programming guidance without revealing the complete solution.

The project uses **Qwen2.5-Coder 1.5B** through the **Ollama** framework, allowing hint generation and evaluation to be performed locally without paid API access or additional model training.

## Dataset

The `synthetic_cases.csv` file contains 15 researcher-authored synthetic introductory Python programming scenarios involving common programming errors and misunderstandings.

Each scenario includes:

- Programming problem
- Incorrect code
- Observed behavior or error message
- Student question
- Previous programming attempt

These scenarios are synthetic and were not collected from actual students. Each programming problem is evaluated under both prompting methods to enable paired comparisons.

## Experimental Configuration

| Parameter | Configuration |
|---|---|
| Language model | Qwen2.5-Coder 1.5B |
| Framework | Ollama |
| Programming language | Python |
| Programming problems | 15 |
| Prompting methods | 2 |
| Temperature settings | 0.2, 0.5, 0.8 |
| Repetitions per condition | 3 |
| Total generated hints | 270 |
| Total evaluated hints | 270 |

The experimental design consists of 15 programming problems, two prompting methods, three temperature settings, and three repetitions per condition, resulting in 270 generated programming hints.

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- [Ollama](https://ollama.com/)
- Qwen2.5-Coder 1.5B
- Git (optional)

### Install Python Dependencies

```bash
pip install ollama pandas matplotlib
```

### Download the Language Model

Install Ollama from [https://ollama.com/](https://ollama.com/) and download the model:

```bash
ollama pull qwen2.5-coder:1.5b
```

Ensure that the Ollama service is running before executing the experiment.

> No OpenAI API key or paid API credits are required.

## Hint Generation

Run a small pilot experiment to verify the configuration:

```bash
python run_experiment.py --limit 3 --repeats 1
```

This generates up to 18 hints for three programming problems across both prompting methods and all three temperature settings.

To execute the complete experiment:

```bash
python run_experiment.py
```

The generated hints are saved in `generated_hints.csv`.

The script supports incremental saving and automatic resumption, allowing interrupted experiments to continue without regenerating completed hints.

## Automated Hint Evaluation

The generated programming hints are evaluated using Qwen2.5-Coder 1.5B as an automated evaluator.

The evaluator receives the complete student context and the generated hint without being explicitly informed of the prompting method used.

### Evaluation Criteria

| Criterion | Scale | Description |
|---|---|---|
| Correctness | 1–5 | Technical accuracy of the hint |
| Relevance | 1–5 | Alignment with the student's programming difficulty |
| Clarity | 1–5 | Understandability of the feedback |
| Helpfulness | 1–5 | Ability to guide independent problem-solving |
| Solution leakage | 0–1 | Whether the hint reveals the complete solution or final fix |

For the four quality metrics, 1 represents the lowest quality and 5 represents the highest quality. For solution leakage, 0 represents no detected leakage and 1 represents detected leakage.

To perform a pilot evaluation of 30 hints:

```bash
python evaluate_hints.py --limit 30
```

To evaluate all generated hints:

```bash
python evaluate_hints.py
```

The evaluation results are saved in `evaluated_hints.csv`.

The evaluator supports automatic retries, incremental saving, and resumption of incomplete evaluations.

> **Note:** To repeat an evaluation from the beginning, back up or rename the existing evaluation CSV before running the script again.

## Statistical Analysis

After completing the evaluations, execute:

```bash
python analyze_results.py
```

The analysis compares baseline and context-aware prompting across the four quality metrics and three temperature settings.

The overall quality score is calculated as the equally weighted average of correctness, relevance, clarity, and helpfulness. Solution leakage is analyzed separately.

Paired statistical comparisons are conducted across the 15 programming problems rather than treating all 270 hints as independent observations.

The analysis generates summary CSV files and visualizations, including:

- `by_method.csv`
- `by_temperature.csv`
- `paired_case_differences.csv`
- `quality_by_method.png`
- `leakage.png`
- `correctness_temperature.png`
- `relevance_temperature.png`
- `clarity_temperature.png`
- `helpfulness_temperature.png`
- `solution_leakage_temperature.png`

## Experimental Results

The completed experiment generated and evaluated 270 programming hints, consisting of 135 baseline hints and 135 context-aware hints.

### Overall Hint Quality

| Metric | Baseline | Context-Aware | Relative Improvement |
|---|---|---|---|
| Correctness | 4.274 | 4.556 | 6.59% |
| Relevance | 4.393 | 4.622 | 5.23% |
| Clarity | 4.385 | 4.622 | 5.41% |
| Helpfulness | 4.385 | 4.622 | 5.41% |
| **Overall Average** | **4.359** | **4.606** | **5.65%** |

Context-aware prompting achieved higher average automated quality ratings across all four evaluation criteria.

### Temperature Analysis

| Temperature | Baseline | Context-Aware |
|---|---|---|
| 0.2 | 4.450 | 4.850 |
| 0.5 | 4.394 | 4.539 |
| 0.8 | 4.233 | 4.428 |

Context-aware prompting outperformed baseline prompting at every tested temperature. Both approaches received their highest average ratings at a temperature of 0.2.

### Statistical Significance

The reported paired t-test across the 15 programming problems produced the following results:

| Statistic | Value |
|---|---|
| Mean overall quality improvement | 0.2463 |
| t-statistic | 4.607 |
| Degrees of freedom | 14 |
| p-value | 0.000407 |
| Paired effect size (Cohen's d<sub>z</sub>) | 1.19 |
| Programming problems with improved ratings | 13 out of 15 |

These findings suggest that context-aware prompting produced statistically significantly higher automated quality ratings within the experimental dataset.

## Evaluator Limitations

Although context-aware prompting received higher automated ratings, several limitations were identified during the evaluation process.

### Solution Leakage Detection

The automated evaluator reported no solution leakage across all 270 hints. However, manual inspection revealed instances where generated hints provided complete corrected solutions.

| Indicator | Baseline | Context-Aware |
|---|---|---|
| Detected solution leakage | 0 | 0 |
| Hints containing code blocks | 66 | 107 |
| Percentage containing code blocks | 48.89% | 79.26% |
| Hints mentioning corrected code | 20 | 72 |

The presence of code blocks does not necessarily indicate solution leakage. Nevertheless, these findings demonstrate that the automated evaluator failed to detect some instances of solution leakage, and the actual leakage rate remains undetermined.

### Evaluation Criteria Differentiation

A total of 269 out of 270 hints received identical relevance, clarity, and helpfulness scores. This suggests that the automated evaluator struggled to distinguish between these evaluation criteria independently.

### Self-Evaluation Bias

The same language model was used for both hint generation and evaluation. This may introduce self-evaluation bias and limit the reliability of the automated quality ratings.

### Dataset Limitations

The dataset consists of only 15 synthetic programming problems rather than actual student submissions. Therefore, the results cannot establish whether context-aware prompting improves real student learning outcomes.

## Experimental Controls and Interpretation

The same language model, programming problems, generation settings within each temperature condition, and evaluation rubric were used across both prompting methods.

The context-aware approach receives additional student-specific information by design. Consequently, the observed improvement supports the potential benefit of additional context but does not isolate the individual contribution of student questions, observed errors, or previous attempts.

The reported statistical significance reflects differences in automated ratings within this synthetic experimental dataset and should not be interpreted as proof of improved educational outcomes.

## Future Work

Future research could investigate the following improvements:

- Conduct independent human evaluations of generated programming hints.
- Use a different language model as an independent automated evaluator.
- Measure agreement between human and automated evaluations.
- Improve solution leakage detection.
- Evaluate the approach using actual student submissions with appropriate consent and research review.
- Expand the dataset to include additional programming problems and difficulty levels.
- Compare different language models and prompting strategies.
- Investigate whether context-aware prompting improves actual student learning and problem-solving abilities.

An additional ablation experiment could introduce a third prompting method that includes observed errors and student questions but excludes previous attempts. This would help isolate the contribution of student programming history to hint quality.

This ablation experiment was not included in the completed 270-hint study.

## Project Structure

```text
Agentic-AI/
├── README.md
├── synthetic_cases.csv
├── run_experiment.py
├── evaluate_hints.py
├── analyze_results.py
├── generated_hints.csv
├── evaluated_hints.csv
└── results/
    ├── by_method.csv
    ├── by_temperature.csv
    ├── paired_case_differences.csv
    ├── quality_by_method.png
    ├── leakage.png
    ├── correctness_temperature.png
    ├── relevance_temperature.png
    ├── clarity_temperature.png
    ├── helpfulness_temperature.png
    └── solution_leakage_temperature.png
```

## Conclusion

The experimental results suggest that incorporating student-specific context into LLM prompts is a promising approach for improving AI-generated programming hints without additional model training.

Context-aware prompting achieved a 5.65% improvement in overall automated quality ratings and outperformed baseline prompting across most programming problems. Lower temperature settings also produced higher average ratings.

However, the experiment identified important weaknesses in automated AI evaluation, particularly in solution leakage detection and differentiation between evaluation criteria.

Further independent evaluation is necessary to determine whether the observed improvements translate into meaningful educational benefits for actual students.

## References

1. Phung et al. (2025). *Bridging Gaps Between Student and Expert Evaluations of AI-Generated Programming Hints.* ACM Learning @ Scale. [https://doi.org/10.1145/3698205.3733932](https://doi.org/10.1145/3698205.3733932)
2. *CodeAid: Evaluating a Classroom Deployment of an LLM-based Programming Assistant that Balances Student and Educator Needs.* (2024). ACM CHI Conference on Human Factors in Computing Systems. [https://doi.org/10.1145/3613904.3642773](https://doi.org/10.1145/3613904.3642773)

## Technologies Used

- Python
- Ollama
- Qwen2.5-Coder 1.5B
- Pandas
- Matplotlib
- Large Language Models (LLMs)
- Prompt Engineering
- Automated Evaluation
- Statistical Analysis
