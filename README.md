# stickerforge 🐾 — сімейні фото → Telegram-стікери

Беремо сотні чи тисячі фото (теки та `.zip`-архіви з iPhone), **алгоритмічно** відбираємо
найкращі кадри, у яких об'єкт легко виділити, далі **ШІ (Claude)** розбирає, що на кожному
фото, і вирішує, як зробити з нього стікер. На виході: готовий набір статичних стікерів
512×512 PNG/WEBP, розкладений за групами, а також (бонус) **анімовані `.tgs`**.

> *English: a local pipeline that scores thousands of photos with Apple Vision + classic
> image processing, lets Claude art-direct the shortlist (category, crop, emoji, caption,
> animation), renders Telegram-compliant stickers with stroke & shadow, and vectorizes them
> into animated TGS (Lottie). Photos never leave your Mac except the shortlist previews sent
> to Claude in phase 2.*

## Чому свій інструмент

Перед тим як писати, я пошукав готові безкоштовні рішення. Окремі частини існують:
[rembg](https://github.com/danielgatis/rembg) прибирає фон, [OsCrop](https://github.com/osmanvision/oscrop)
обрізає до 512×512, є iOS-застосунки на кшталт Stickerpunk чи StickFun. Але немає нічого, що
робило б усе разом: відбирало найкращі кадри з сотень, розуміло вміст через ШІ, групувало й
робило анімовані TGS. Тому тут усе написано з нуля, а для виділення об'єкта взято
вбудований у macOS Apple Vision (безкоштовно, офлайн, добре працює і з людьми, і з котами).

## Як це працює

```
фото/zip ─► Фаза 1 (алгоритм) ─► шортлист ─► Фаза 2 (ШІ) ─► рендер PNG/WEBP ─► Фаза 3 (TGS)
```

### Фаза 1 — алгоритмічний відбір (`scan`, `select`)

* Перебирає теки й zip-архіви напряму (без повного розпакування). **Відкидає відео**
  (`.mov/.mp4/...`) і нестандартні файли.
* Swift-хелпер [`native/vision_probe.swift`](native/vision_probe.swift) на Apple Vision для
  кожного фото: декодує HEIC/JPEG/PNG з урахуванням EXIF-орієнтації, вирізає об'єкти
  (*subject lifting*, окремі екземпляри), рахує естетичну оцінку кадру, знаходить обличчя
  (з якістю), котів/собак, людей, саліентність і теги сцени.
* Жорсткі фільтри: скріншоти та «не камерні» PNG, документи/чеки (*utility*), панорами,
  дрібні зображення, кадри без об'єкта, який можна виділити.
* Оцінка 0–100 (див. [`metrics.py`](stickerforge/metrics.py)):

  | метрика | що означає |
  |---|---|
  | **contrast** | ΔE (CIELAB) між смугою всередині маски та смугою фону зовні, по 16 секторах; що вищий контраст, то легше вирізати |
  | **crisp** | наскільки впевнена маска на краю (мало «напівпрозорих» пікселів) |
  | **border** | об'єкт не обрізаний рамкою (людину по пояс можна, кота навпіл не можна) |
  | **area / solidity** | розумний розмір об'єкта, цільний силует без уламків |
  | **sharpness** | дисперсія Лапласіана на об'єкті + бонус, коли фон розмитий (боке) |
  | **exposure** | об'єкт не пересвічений і не в тіні |
  | **subject / aesthetics** | якість облич / впевненість детекції тварин + естетика Vision |

* Дедуплікація серій (dHash + час зйомки), збалансований шортлист за людьми та тваринами
  (за назвою теки), контактні аркуші `work/sheets/*.jpg` для перегляду.

### Фаза 2 — ШІ-арт-директор (`analyze`) + рендер (`render`)

Для кожного фото з шортлиста Claude отримує композит: ліворуч оригінал з пронумерованими
контурами вирізаних об'єктів, праворуч поточний виріз. Відповідь приходить як структурований
JSON ([`StickerPlan`](stickerforge/ai.py)):
опис, хто на фото, чи брати, оцінка 1–10, **категорія** (`tender` ніжні / `funny` смішні /
`info` інформаційні), **solo/group**, які об'єкти лишити, кроп (`full` / `upper_body` / `face`),
емодзі, підпис, стиль анімації.

Провайдери:

| `--provider` | що потрібно |
|---|---|
| `anthropic` (за замовчуванням) | Claude API через офіційний SDK, модель `claude-opus-5-5`. Авторизація: `ant auth login` або `ANTHROPIC_API_KEY`. Увімкнено server-side fallback на випадок відмови класифікатора |
| `claude-code` | локальний [Claude Code](https://claude.com/claude-code) у headless-режимі (`claude -p`) з вашим звичайним логіном, ключ не потрібен |
| `manual` | пише `work/ai/REQUEST.md` + картинки; відповіді кладете у `work/ai/manual_plans.json` |

Рендер ([`render.py`](stickerforge/render.py)) зроблено за рекомендаціями Telegram:
**512×512, прозорий фон, ≤256 КБ** (поріг строгіший за офіційні 512 КБ), білий заокруглений
контур, м'яка тінь, безпечні поля. Ще він чистить маску (прибирає дрібні уламки, закриває дірки,
зрізає ореол фону), м'яко підтягує рівні й насиченість, підшарплює після збільшення.
Підписи кирилицею (SF Rounded Heavy / Arial Black) мають колір за категорією.
Якщо PNG виходить більшим за ліміт, його автоматично квантує; додатково створюється WEBP.

Результат лягає в `work/out/static/<категорія>/<solo|group>/`, плюс `pack.json`
(емодзі, підписи, описи) і `preview_static.jpg`.

### Фаза 3 — анімовані TGS (`animate`)

TGS — це gzip-нутий Lottie JSON, і він **має бути чисто векторним** (512×512, 60 fps, ≤3 с,
≤64 КБ). Тому кожен стікер постеризується (mean-shift + k-means у Lab) і трасується у векторні
шари за схемою «стопки» вкладених шарів за яскравістю: так між кольорами немає щілин.
Контури згладжуються в Безьє (Catmull-Rom). Деталізація автоматично зменшується, доки файл не
влізе в ліміт. Поверх накладається безшовна петля, яку обрав ШІ: `bounce`, `wiggle`,
`pulse`, `shake`, `float`, `peek`, `spin`. Кожен файл проходить валідацію, а з тих самих
векторів рендериться GIF-прев'ю. Стиль виходить «векторно-мальований», фотореалізму в TGS
немає за визначенням формату.

## Встановлення

Потрібні macOS 14+ (Vision subject lifting; естетична оцінка з'являється з macOS 15), Xcode
Command Line Tools (`swiftc`) і Python 3.10+.

```bash
git clone https://github.com/MaxDonchenko/tg-sticker-forge && cd tg-sticker-forge
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp family.example.json family.json   # опишіть свою сім'ю та підказки за назвами тек
```

Swift-хелпер компілюється автоматично під час першого запуску.

## Використання

```bash
W=~/Pictures/stickers-work          # робоча тека (кеш, звіти, результат)
python -m stickerforge --work $W scan ~/Pictures/family-export      # теки та .zip
python -m stickerforge --work $W select -n 120                       # шортлист + контактні аркуші
python -m stickerforge --work $W analyze --provider claude-code      # або anthropic / manual
python -m stickerforge --work $W render --max 60                     # PNG/WEBP 512×512
python -m stickerforge --work $W animate --max 20                    # .tgs + gif-прев'ю
```

Усі кроки відновлюються після перерви. `rescore` перераховує фазу 1 з кешу, якщо захочете
підкрутити ваги в `metrics.py`.

### Завантаження в Telegram

Можна вручну через [@Stickers](https://t.me/Stickers) (файли й емодзі беріть з `pack.json`),
а можна автоматично через Bot API:

```bash
export TELEGRAM_BOT_TOKEN=...        # бот з @BotFather; натисніть /start у своєму боті
python -m stickerforge --work $W upload --name family_by_<botname> --title "Наша сімʼя" --user-id <id>
python -m stickerforge --work $W upload --kind animated --name family_anim_by_<botname> --title "Наша сімʼя ✨" --user-id <id>
```

## Приватність

* Фаза 1 повністю офлайн, на пристрої.
* У фазі 2 у Claude йдуть **лише** зменшені превʼю шортлиста.
* `.gitignore` не пускає в git жодних фото, робочих тек і вашого `family.json`.

## Тести

```bash
.venv/bin/python -m unittest -v      # офлайн: контур, ліміт розміру, валідність TGS
```

MIT License.
