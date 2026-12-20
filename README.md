# 📊 Agentic Docs RAG

יישום RAG שסורק את קבצי ה-md שכלי Agentic Coding (Claude Code, Kiro) מייצרים תוך כדי עבודה, מאחד אותם לשכבת ידע אחת, ומאפשר לשאול עליהם שאלות בצ'אט.

**למי זה מיועד:** מתכנתים שרוצים להבין על מה כלי ה-AI מתבססים כשהם מקבלים החלטות, ומפתחים חדשים שמצטרפים לצוות ורוצים להבין "מה הולך פה".

---

## 🛠️ סטאק טכנולוגי

| רכיב | שימוש |
|---|---|
| **LlamaIndex** | Loading, Chunking, Retrieval, Synthesis, Workflows, Structured Extraction, Router |
| **Cohere** | Embeddings (`embed-multilingual-v3.0`) ו-LLM (`command-a-03-2025`) |
| **Pinecone** | מסד נתונים וקטורי |
| **Gradio** | ממשק צ'אט |

---

## 🏗️ ארכיטקטורה

```
StartEvent(question)
   ↓
[validate_query] ── question empty/too short → StopEvent
   ↓
[route]  (LLMSingleSelector)
   ├── semantic ──→ [retrieve] → [evaluate] ── low scores → [rewrite_query] → back to retrieve (up to 2 tries)
   │                                  ↓                                       └→ StopEvent("not found")
   │                             [synthesize] → StopEvent(answer + sources)
   │
   └── structured ─→ [build_and_run_query] the LLM builds a filter by the schema, Python filters the JSON
                          ├── no results → falls back to the semantic path
                          ↓
                     [structured_answer] → StopEvent(answer + sources)
```

תרשים אינטראקטיבי: [`workflow_flow.html`](workflow_flow.html)

### שני מקורות ידע
1. **שכבה סמנטית (Pinecone):** כל קבצי ה-md נחתכים לפי כותרות Markdown (`MarkdownNodeParser`) ואחר כך לפי אורך (`SentenceSplitter`). לכל קטע נשמר metadata: כלי, קובץ, כותרת הסעיף (`header_path`) ותאריך שינוי.
2. **שכבה מובנית (`data/extracted.json`):** LLM מחלץ מכל סעיף שלושה סוגי פריטים לפי סכמת Pydantic:
   - **decisions:** title, summary, tags, date, status (`active` / `superseded`)
   - **rules:** rule, scope, notes
   - **warnings:** area, message, severity
   לכל פריט נשמרים מקור (כלי, קובץ, anchor) ו-`observed_at`.

---

## 📁 מבנה הפרויקט

| קובץ | תפקיד |
|---|---|
| `loader.py` | טעינת קבצי ה-md משתי התיקיות, כולל metadata |
| `create_index.py` | יצירת ה-Index ב-Pinecone (פעם אחת) |
| `prepare.py` | Chunking, Embedding ושמירה ב-Pinecone |
| `extract.py` | חילוץ נתונים מובנים ל-`data/extracted.json` |
| `agent.py` | שלב א': MVP עם `RetrieverQueryEngine` |
| `workflow_agent.py` | שלבים ב'+ג': Workflow מבוסס אירועים עם Router |
| `draw_flow.py` | יצירת תרשים הזרימה |

---

## 🚀 הרצה

```bash
# 1. Environment (Python 3.10+)
python3.12 -m venv venv
source venv/bin/activate
pip install llama-index-core llama-index-embeddings-cohere llama-index-llms-cohere \
            llama-index-vector-stores-pinecone pinecone python-dotenv gradio

# 2. API keys - create a .env file:
#    COHERE_API_KEY=...
#    PINECONE_API_KEY=...

# 3. Build the knowledge base (once, or after the md files change)
python create_index.py   # first time only
python prepare.py        # semantic layer
python extract.py        # structured layer

# 4. Chat
python workflow_agent.py   # then open http://127.0.0.1:7860
```

הנתיבים לתיקיות המקור מוגדרים ב-`loader.py` (`../streeng_kiro`, `../libary_app`).

---

## 🙋 דוגמאות לשאלות

| שאלה | מסלול | למה |
|---|---|---|
| "מה הצבע העיקרי של העיצוב?" | 🔎 semantic | עובדה ספציפית |
| "What framework does the game client use?" | 🔎 semantic | עובדה ספציפית |
| "איזה רכיב מוגדר כרגיש?" | 🔎 semantic | נושא אחד |
| "תן לי רשימה של כל ההחלטות הטכניות" | 🗂️ structured | צריך כיסוי מלא |
| "מה הצבע העיקרי העדכני?" | 🗂️ structured | עדכניות (`status=active`) |
| "אילו דברים סומנו כרגישים בשבוע האחרון?" | 🗂️ structured | סינון לפי זמן (`since_days=7`) |
| "מי המנכ"ל?" | 🔎 → ניסוח מחדש → "לא נמצא" | אין מידע בתיעוד, והמערכת לא ממציאה |

---

## 💡 דיון: תכנון ה-Workflow

**איך מחלקים ל-Steps?**
כל Step אחראי על פעולה אחת, עם קלט ופלט ברורים. נקודה שבה הזרימה יכולה להתפצל (תוצאות טובות או חלשות, מסלול סמנטי או מובנה) היא גבול טבעי בין צעדים.

**האם Step חייב לכלול קריאה ל-LLM?**
לא. `validate_query`, `evaluate` והסינון של ה-JSON הם לוגיקת Python פשוטה: מהירה, זולה ודטרמיניסטית. LLM משמש רק במקומות שבאמת דורשים הבנה של שפה: ניתוב, ניסוח מחדש, בניית שאילתה וניסוח תשובה.

**האם נדרש State?**
כן. `evaluate` צריך לדעת כמה ניסיונות כבר היו, ו-`synthesize` צריך את השאלה *המקורית*, כי אחרי ניסוח מחדש השאילתה שעוברת באירועים כבר שונה ממנה.

**מה ב-Event ומה ב-State?**
- **Event:** מה שהצעד הבא צריך עכשיו (השאילתה הנוכחית, הקטעים שנמצאו, הפריטים שסוננו).
- **State:** מה שרלוונטי לכל אורך הריצה (השאלה המקורית, מונה הניסיונות).

---

## 🔍 רפלקציה

**שינויים קטנים עם השפעה גדולה**
- **סף הדמיון (`MIN_SCORE`):** בסף 0.3 המערכת הציגה "מקורות" גם לשאלות שאין להן תשובה. בדקתי את הציונים: שאלה רלוונטית קיבלה כ-0.6, ושאלה לא רלוונטית לכל היותר 0.43. סף של 0.45 הפריד ביניהן.
- **ניסוח מחדש יכול "לרמות" את הסף:** אחרי ניסוח מחדש, "מי המנכ"ל" הפכה ל"מי המנהל הכללי של **הפרויקט**". המילה "פרויקט" מופיעה בכל התיעוד, אז הציון עלה למרות שהשאלה עדיין לא רלוונטית.
- **חילוץ לפי קובץ לעומת חילוץ לפי סעיף:** כשה-LLM קיבל קובץ שלם, הוא חילץ רק את ההחלטות הראשונות, ופספס לגמרי את החלטות הצבע. כשחילצתי לפי סעיף, הכיסוי עלה מ-29 ל-122 החלטות, והחלפות זוהו (`superseded`).
- **שיטת החילוץ תלויה במודל:** `structured_predict` (קריאה לכלים) נכשל עם Cohere על סכמה מקוננת, כי הפריטים חזרו כמחרוזות. `LLMTextCompletionProgram` עם אותה סכמה עבד.
- **חיתוך הקלט ל-LLM:** בתחילה נשלחו ל-LLM רק 60 פריטים, ולכן "כל ההחלטות" החזירה רשימה חלקית. מעבר לייצוג מקוצר של כל פריט פתר את זה.

**איפה ה-Agent עדיין נופל**
- **הניתוב לא מושלם:** "האם קיימת מגבלה טכנית שחוזרת בכמה מסמכים?" נותבה לחיפוש סמנטי, למרות שהיא מופיעה כדוגמה בתיאור המסלול המובנה. התשובה יצאה חלקית (2 מסמכים במקום 4).
- **שאלות זמן לא אמינות:** `observed_at` הוא תאריך השינוי של הקובץ, לא תאריך ההחלטה עצמה. כל הקבצים נוצרו באותו יום, וקבצי Kiro קיבלו את תאריך ההורדה.
- **ה-LLM מסנן בלי שביקשו:** ברשימת "כל ההחלטות" הוא השמיט את החלטות Kiro, כי זיהה שהן שייכות לפרויקט אחר.
- **הסף כויל על מעט שאלות**, ולכן לא בטוח שהוא מתאים לכל השאלות.

**מה הייתי משדרגת**
- סינכרון אוטומטי: לזהות קבצים שהשתנו לפי hash, ולעדכן רק אותם באינדקס ובחילוץ.
- איחוד כפילויות: אותה אזהרה על `fines.py` חולצה מ-4 קבצים.
- Reranker (למשל Cohere Rerank) במקום סף קבוע.
- ניתוב היברידי: כללים פשוטים (המילים "כל", "רשימה", "עדכני", "שבוע") לפני ה-LLM.
- סט שאלות לבדיקה (evaluation) עם תשובות ידועות, כדי למדוד את ההשפעה של כל שינוי.
