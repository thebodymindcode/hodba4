# -*- coding: utf-8 -*-
"""
runway_landing.py — генерация картинок для лендинга через Runway API.

В отличие от карусели, у лендинга картинки разного формата (широкий hero,
портретные карточки, фото автора и т.п.), поэтому формат задаётся на каждую
картинку отдельно полем "ratio".

МОДЕЛЬ: gemini_image3.1_flash (Nano Banana 2). Фолбэк: gemini_image3_pro,
        gemini_2.5_flash, gen4_image. Тот же SDK, что в dark-carousel.
КЛЮЧ:   переменная окружения RUNWAYML_API_SECRET (в файлах не хранится).

СПЕК:   images.json рядом с лендингом:
        {
          "slug": "vybor",
          "style_base": "общая база стиля картинок этого пресета (англ., 1 фраза)",
          "negative": "no text, no watermark, no faces ...",   # необязательно
          "images": [
            {"id": "hero",  "ratio": "1920:1080", "prompt": "..."},
            {"id": "author","ratio": "1080:1350", "prompt": "..."}
          ]
        }
        Итог: images/<id>.png рядом с images.json. prompt для картинки =
        prompt + " " + style_base + " " + negative (склейка в этом скрипте).

ЗАПУСК:
    python3 engine/runway_landing.py out/<slug>/images.json
    python3 engine/runway_landing.py out/<slug>/images.json --force
    python3 engine/runway_landing.py out/<slug>/images.json --only hero,author

ФОРМАТЫ (ratio) gen4_image (основная модель для лендингов): широкие 1920:1080 / 1808:768 /
1360:768 / 2112:912, квадрат 1024:1024 / 1080:1080, портрет 1080:1920 / 1080:1440 / 1440:1080 /
1168:880. ВАЖНО: 1080:1350 НЕ валиден для gen4 — для портрета бери 1080:1440 или 1080:1920.
Если модель не приняла формат — скрипт пробует фолбэк-модели (Nano Banana).
"""
import json, os, sys

# Для лендингов основная модель — gen4_image: она принимает широкие/портретные форматы
# (hero 1920:1080, портрет 1080:1440 и т.п.). Nano Banana (gemini_*) эти форматы отвергает
# ("Validation of body failed"), поэтому держим её фолбэком.
MODEL          = "gemini_image3.1_flash"
MODEL_FALLBACK = ["gemini_image3_pro", "gemini_2.5_flash", "gen4_image"]
DEFAULT_RATIO  = "1920:1080"
OUTPUT_COUNT   = 1
MAXLEN         = 1000
NEG_DEFAULT    = ("No text, no letters, no numbers, no readable words, no watermark, no logo, "
                  "no real or recognizable faces unless explicitly a portrait photo.")


def errmsg(e):
    b = getattr(e, "body", None)
    if isinstance(b, dict) and b.get("error"):
        return str(b["error"])
    return str(e)


def build_prompt(img, style_base, negative):
    parts = [img["prompt"].strip()]
    if style_base:
        parts.append(style_base.strip())
    parts.append((negative or NEG_DEFAULT).strip())
    body = " ".join(p for p in parts if p)
    if len(body) > MAXLEN:
        keep = MAXLEN - len(style_base or "") - len(negative or NEG_DEFAULT) - 2
        body = " ".join([img["prompt"].strip()[:max(0, keep)].rstrip(),
                         (style_base or "").strip(), (negative or NEG_DEFAULT).strip()]).strip()
        print(f"  [warn] промт '{img['id']}' обрезан до {MAXLEN} символов")
    return body


def generate(spec_path, force=False, only=None):
    spec = json.load(open(spec_path, encoding="utf-8"))
    images = spec.get("images") or []
    if not images:
        sys.exit("[runway] в images.json нет списка \"images\"")
    style_base = spec.get("style_base", "")
    negative   = spec.get("negative", "")

    if not os.environ.get("RUNWAYML_API_SECRET"):
        sys.exit("[runway] нет ключа RUNWAYML_API_SECRET в окружении. "
                 "Положи его в ~/.zshenv и ~/.zshrc:  export RUNWAYML_API_SECRET=...  и открой новый терминал.")

    from runwayml import RunwayML
    from runwayml import APIStatusError, APIConnectionError, APITimeoutError
    from runwayml import TaskFailedError
    import urllib.request, time

    client = RunwayML(max_retries=4, timeout=120.0)

    def create(mdl, prompt, ratio, attempts=3):
        for k in range(1, attempts + 1):
            try:
                return client.text_to_image.create(
                    model=mdl, ratio=ratio, prompt_text=prompt, output_count=OUTPUT_COUNT,
                ).wait_for_task_output(timeout=600)
            except (APIConnectionError, APITimeoutError) as ce:
                if k == attempts:
                    raise
                wait = 5 * k
                print(f"  [retry] сетевой таймаут ({type(ce).__name__}), попытка {k}/{attempts}, жду {wait}с …")
                time.sleep(wait)

    outdir = os.path.join(os.path.dirname(os.path.abspath(spec_path)), "images")
    os.makedirs(outdir, exist_ok=True)

    model = MODEL
    done, skipped, failed = [], [], []
    for img in images:
        iid = img["id"]
        if only and iid not in only:
            continue
        dst = os.path.join(outdir, f"{iid}.png")
        if os.path.exists(dst) and not force:
            print(f"[runway] {iid}.png уже есть — пропускаю (--force чтобы перегенерить)")
            skipped.append(iid); continue
        ratio = img.get("ratio", DEFAULT_RATIO)
        prompt = build_prompt(img, style_base, negative)
        print(f"[runway] {iid} ({ratio}) -> Nano Banana 2 [{model}] ...")
        try:
            task = create(model, prompt, ratio)
        except (APIConnectionError, APITimeoutError) as e:
            print(f"  [fail] {iid}: сеть не отвечает ({type(e).__name__})"); failed.append(iid); continue
        except TaskFailedError as e:
            print(f"  [fail] {iid}: задача отклонена движком (модерация или сбой), пропускаю")
            failed.append(iid); continue
        except APIStatusError as e:
            msg = errmsg(e)
            if e.status_code in (401, 403) or "credit" in msg.lower() or "кредит" in msg.lower():
                sys.exit(f"\n[runway] СТОП: {msg}\n  Это проблема аккаунта, не кода. "
                         f"Пополни кредиты/проверь ключ на dev.runwayml.com и запусти снова.")
            if model == MODEL and e.status_code in (400, 404):
                ok = False
                for alt in MODEL_FALLBACK:
                    print(f"  [warn] {model}: {msg} — пробую {alt}")
                    try:
                        task = create(alt, prompt, ratio); model = alt
                        print(f"  [info] переключился на модель {model}"); ok = True; break
                    except APIStatusError as e2:
                        m2 = errmsg(e2)
                        if e2.status_code in (401, 403) or "credit" in m2.lower():
                            sys.exit(f"\n[runway] СТОП: {m2} (модель {alt} принята API, дело в аккаунте).")
                        continue
                if not ok:
                    print(f"  [fail] {iid}: ни одна модель не приняла запрос ({msg})"); failed.append(iid); continue
            else:
                print(f"  [fail] {iid}: {msg}"); failed.append(iid); continue

        url = task.output[0]
        urllib.request.urlretrieve(url, dst)
        print(f"  [ok] -> {dst}")
        done.append(iid)

    print(f"\n[runway] модель: {model} | по 1 картинке на промт")
    print(f"[runway] готово: {done or '-'} | пропущено: {skipped or '-'} | сбой: {failed or '-'}")
    return failed


if __name__ == "__main__":
    args = sys.argv[1:]
    spec_path = next((a for a in args if a.endswith(".json")), None)
    if not spec_path:
        sys.exit("usage: python3 engine/runway_landing.py out/<slug>/images.json [--force] [--only hero,author]")
    force = "--force" in args
    only = None
    if "--only" in args:
        only = {x.strip() for x in args[args.index("--only") + 1].split(",")}
    fail = generate(spec_path, force=force, only=only)
    sys.exit(1 if fail else 0)
