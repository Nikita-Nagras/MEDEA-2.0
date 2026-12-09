import os

from evaluation.evaluation import evaluate_texts


eval_folder = "eval_texts"

texts = []

for filename in os.listdir(eval_folder):

    if not filename.endswith(".txt"):
        continue

    path = os.path.join(
        eval_folder,
        filename
    )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        texts.append({
            "head": filename,
            "text": file.read()
        })


results = evaluate_texts(texts)


print(results)


results.to_csv(
    "results/evaluation_results.csv",
    index=False
)
