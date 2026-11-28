
import csv, os, argparse, time
from pathlib import Path
from ollama import Client, ResponseError

REQUIRED = ("case_id", "problem", "incorrect_code", "observed_behavior", "student_question", "previous_attempt")
TEMPERATURES = (0.2, 0.5, 0.8)
FIELDS=['case_id','method','temperature','repeat','model','prompt','hint','latency_seconds']

ROOT=Path(__file__).parent

def make_prompt(case, method):
    base=(
            'You are a programming tutor. Give one short, actionable HINT, not a full '
            'solution or corrected code. Ask a guiding question if useful. '
            'Do not reveal the final fix.\n'
            f'Problem: {case['problem']}\n'
            f'Student code:\n{case['incorrect_code']}'
    )
    if method=='context':
        base += (
            f"\nObserved behavior: {case['observed_behavior']}"
            f"\nStudent question: {case['student_question']}"
            f"\nPrevious attempt: {case['previous_attempt']}"
        )
    return base+'\nHint:'

def main():
    ap=argparse.ArgumentParser(description="Compare local LLM hint prompting methods")
    ap.add_argument('--model',default=os.getenv('OLLAMA_MODEL','qwen2.5-coder:1.5b'))
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--limit',type=int,default=15)
    ap.add_argument('--input', type=Path, default=ROOT / 'synthetic_cases.csv')
    ap.add_argument('--output',type=Path, default=ROOT/'generated_hints.csv')
    ap.add_argument('--host', default=os.getenv('OLLAMA_HOST','http://127.0.0.1:11434'))
    args=ap.parse_args()

    if args.limit < 1 or args.repeats < 1:
        ap.error("--limit and --repeats must be positive integers")

    with args.input.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(REQUIRED) - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Missing dataset columns: {', '.join(sorted(missing))}")
        cases = list(reader)[:args.limit]
    if not cases:
        raise SystemExit("Dataset contains no cases")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    exists = args.output.is_file() and args.output.stat().st_size > 0
    if exists:
        with args.output.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                completed.add((row['case_id'], row["method"], row["temperature"], row["repeat"], row['model']))

    client = Client(host=args.host, timeout=600)
    models = client.list()

    available = [m.model for m in models.models]
    if args.model not in available:
        print(f"Warning: {args.model!r} not listed locally. Run: ollama pull {args.model}")

    planned = len(cases) * 2 * len(TEMPERATURES) * args.repeats
    print(f"Model: {args.model} | Cases: {len(cases)} | Planned hints: {planned}")
    print(f"Output: {args.output}")
    generated = 0
    skipped = 0

    with args.output.open('a',newline='',encoding='utf-8') as f:

        w=csv.DictWriter(f,fieldnames=FIELDS)
        if not exists:
            w.writeheader()
            f.flush()
        for c in cases:
            for method in ('baseline','context'):
                for temp in TEMPERATURES:
                    for repeat in range(1,args.repeats+1):
                        key=(c['case_id'],method,str(temp),str(repeat), args.model)
                        if key in completed:
                            skipped += 1
                            continue
                        prompt=make_prompt(c,method)
                        start=time.monotonic()
                        try:
                            result=client.chat(model=args.model,messages=[{'role':'user','content':prompt}],options={"temperature": temp, "num_predict": 180},)
                            message = result["message"]
                            hint = (message.get("content") or "").strip()
                            if not hint:
                                raise ValueError("Model returned an empty hint")

                        except (ResponseError, Exception) as e:
                            print(f'Stopped at {c['case_id']} / {method} / {temp} / repeat {repeat} : {e}')
                            print("Completed rows saved")
                            return
                        w.writerow({
                            "case_id" : c['case_id'], "method" : method,
                            "temperature" : temp, "repeat" : repeat,
                             "model" : args.model, "prompt" : prompt, "hint" : hint,
                            "latency_seconds" : round(time.monotonic()-start,3),
                        })
                        f.flush()
                        completed.add(key)
                        generated += 1
                        print(f"[{generated} new] {c["case_id"]} | {method} | temp={temp} | repeat={repeat}")
    print(f"Finished. New hints: {generated}; already present: {skipped}; CSV: {args.output}")
    print("Next: rate correctness, relevance, clarity, ")

if __name__=='__main__':
    main()
