# Deep Learning HW3 — NLP (Transformer)

Реализация общих компонентов Transformer (токенизация, эмбеддинги,
attention, encoder) и NLP-варианта 4N: классификация русских запросов MASSIVE.

- [Общие компоненты и проверка](docs/shared_sections.md)
- [Условие и запуск NLP-варианта](README_NLP.md)
- [Условие раздела 4N](docs/homework_nlp.md)
- [Отчёт и результаты](results/nlp/report.md)
- [Сравнение токенизаторов](results/nlp/tokenization_analysis.json)

```bash
python -m pytest -q tests
python -m scripts.analyze_tokenization
python -m scripts.train_text --model scratch --num-workers 0
python -m scripts.train_text --model pretrained --num-workers 0
python -m scripts.train_text --model pretrained --unfreeze-backbone --num-workers 0
```

В сдачу входят результаты полных запусков (без `--fast`).
Для общих разделов использована доступная информация о требованиях; полный
официальный документ `docs/homework.md` и штатный CI не входят в данную копию.
