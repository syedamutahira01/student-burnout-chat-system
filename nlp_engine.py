import re
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Ensure VADER Lexicon is downloaded
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)


# ---------------------------------------------------------------------------
# Scoring constants
# ---------------------------------------------------------------------------
MILD_POINTS = 8        # a mild distress phrase ("tired", "deadline")
STRONG_POINTS = 24     # a strong distress phrase ("exhausted", "hopeless")
INTENSIFIER_BOOST = 1.4

CONCERN_FLOOR = 8        # any real (non-negated) concern scores at least this, so the
                         # app never says "Doing Well" while the student is worried

HIGH_THRESHOLD = 54      # risk score >= 54 -> High Risk
MODERATE_THRESHOLD = 30  # risk score >= 30 -> Moderate Risk

NEGATORS = {"not", "no", "never", "dont", "don't", "isn't", "isnt", "aren't", "arent",
            "wasn't", "wasnt", "without", "hardly"}
URDU_POST_NEGATORS = {"nahi", "nahin", "nahee"}   # "tension nahi hai" = "I have no tension"
INTENSIFIERS = {"very", "so", "extremely", "really", "completely", "totally", "too",
                "absolutely", "constantly", "always", "severely", "utterly",
                "bohat", "bohot", "boht", "buhat"}

# Phrases that signal the person is coping well (reduce the score a little)
PROTECTIVE = [
    "going well", "doing well", "doing great", "doing good", "feeling good", "feeling great",
    "feeling better", "managing fine", "managing well", "under control", "relaxed", "happy",
    "motivated", "confident", "enjoying", "excited", "proud", "hopeful", "grateful", "balanced",
]

# Signals that part of the message is positive ("studies are going perfect, just...")
POSITIVE_RE = re.compile(
    r"\b(going (well|fine|good|great|perfect\w*|smooth\w*)|gone (well|fine|good|great|perfect\w*)|"
    r"working well|doing (well|fine|good|great|okay|ok)|all good|all fine|perfect\w*|"
    r"managing (well|fine))\b", re.I)

# Someone else is harming / threatening the student: needs a safety-focused reply, not just comfort
SAFETY_CONCERN_PHRASES = ["bullied", "bullying", "harass*", "abus*", "blackmail*", "threaten*",
                          "stalk*", "ragging", "forcing me", "forced me", "touched me"]

# Themes that are NOT burnout: use "stress / distress" wording instead of "burnout" wording
LIFE_DIMENSIONS = {"Career & Future Uncertainty", "Relationships & Personal Issues",
                   "Grief & Loss", "Health Worries", "Other Personal Struggles"}
LIFE_LABELS = {"Early Burnout Signs": "Heavy Stress", "Moderate Burnout": "Significant Distress",
               "Severe Burnout Risk": "Severe Distress"}
LIFE_MEANING = {
    "Mild Stress": "This looks like understandable pressure rather than burnout. It's worth talking it through before it grows.",
    "Early Burnout Signs": "This is weighing on you more than usual, and it's a good time to lean on the people around you.",
    "Moderate Burnout": "You seem to be carrying a heavy emotional load, and extra support would genuinely help.",
    "Severe Burnout Risk": "What you describe sounds very heavy, and speaking with a professional soon is strongly recommended.",
}

# Self-harm / suicide language. Deliberately NOT filtered by negation: for a safety
# check it is better to show support once too often than to miss a real disclosure.
CRISIS_PHRASES = [
    "kill myself", "suicide", "suicidal", "end my life", "end it all", "want to die",
    "wanna die", "wish i was dead", "wish i were dead", "dont want to live", "don't want to live",
    "no reason to live", "better off dead", "hurt myself", "harm myself", "self harm",
    "self-harm", "cut myself", "take my own life", "khudkushi", "khud kushi",
    "marna chahta", "marna chahti", "jaan de dun", "jaan dedo",
]

# Greetings / thanks (so "hi" doesn't get analysed as distress)
GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|salam|salaam|assalam[\w\s-]*|aoa|good (morning|evening|afternoon))\b[\s!.,]*\w{0,12}[\s!.?]*$",
    re.I)
THANKS_RE = re.compile(r"\b(thanks|thank you|thx|shukriya|jazak\w*)\b", re.I)
TIPS_RE = re.compile(
    r"\b(tips?|advice|suggest\w*|what (should|can|do) i do|how (do|can|to)|help me|any ways?|coping)\b", re.I)


class AdvancedBurnoutAnalyzer:
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()

        # Mapped Healthcare Facilities for Cities in Pakistan
        self.pakistan_hospitals = {
            "Karachi": [
                "Aga Khan University Hospital (Psychiatry Department) - Stadium Road, Karachi",
                "Karachi Psychiatric Hospital - Nazimabad, Karachi",
                "Civil Hospital Karachi (Department of Psychiatry) - Dow Medical College",
                "Jinnah Postgraduate Medical Centre (JPMC) - Mental Health Unit, Karachi"
            ],
            "Lahore": [
                "Punjab Institute of Mental Health (PIMH) - Jail Road, Lahore",
                "Mayo Hospital Psychiatric Department - Anarkali, Lahore",
                "Services Hospital Mental Health Wing - Jail Road, Lahore",
                "Combined Military Hospital (CMH) Lahore - Psychiatry Dept"
            ],
            "Islamabad / Rawalpindi": [
                "PIMS Hospital Psychiatric Unit - Sector G-8/3, Islamabad",
                "Shifa International Hospital (Psychiatry Dept) - Sector H-8/4, Islamabad",
                "Benazir Bhutto Hospital Psychiatry Department - Murree Road, Rawalpindi",
                "Armed Forces Institute of Mental Health (AFIMH) - Rawalpindi"
            ],
            "Peshawar": [
                "Khyber Teaching Hospital (Department of Psychiatry) - Peshawar",
                "Lady Reading Hospital - Mental Health Centre, Peshawar",
                "Hayatabad Medical Complex (HMC) Psychiatry Ward - Peshawar"
            ],
            "Quetta": [
                "Bolan Medical Complex Hospital (Psychiatry Ward) - Quetta",
                "Combined Military Hospital (CMH) Quetta"
            ],
            "Multan": [
                "Nishtar Hospital Psychiatry Department - Nishtar Road, Multan"
            ],
            "Faisalabad": [
                "Allama Iqbal Memorial Hospital / Allied Hospital - Faisalabad"
            ],
            "Khairpur / Sukkur": [
                "Gambat Institute of Medical Sciences (GIMS) - Khairpur, Sindh",
                "Civil Hospital Sukkur (Psychiatry Ward) - Sukkur, Sindh",
                "LUMHS Jamshoro / Hyderabad Regional Center"
            ],
            # ---- Additional cities (added) ----
            "Hyderabad": [
                "Liaquat University Hospital (Psychiatry Dept) - Jamshoro / Hyderabad",
                "Civil Hospital Hyderabad (Psychiatry Unit) - Hyderabad, Sindh",
                "Isra University Hospital - Hyderabad Bypass, Hyderabad"
            ],
            "Larkana": [
                "Chandka Medical College Hospital (CMC) - Larkana, Sindh",
                "Shaheed Mohtarma Benazir Bhutto Medical University Hospital - Larkana"
            ],
            "Nawabshah (Shaheed Benazirabad)": [
                "People's Medical University Hospital (PUMHSW) - Nawabshah, Sindh",
                "Civil Hospital Nawabshah - Nawabshah, Sindh"
            ],
            "Mirpurkhas": [
                "Civil Hospital Mirpurkhas - Mirpurkhas, Sindh",
                "Liaquat University Hospital (nearest tertiary centre) - Hyderabad / Jamshoro"
            ],
            "Gujranwala": [
                "Gujranwala Teaching Hospital (Psychiatry Dept) - Gujranwala",
                "DHQ Hospital Gujranwala - Gujranwala",
                "Combined Military Hospital (CMH) Gujranwala Cantt"
            ],
            "Sialkot": [
                "Sialkot Allama Iqbal Memorial Teaching Hospital - Sialkot",
                "Combined Military Hospital (CMH) Sialkot"
            ],
            "Sargodha": [
                "Mother & Child Hospital / DHQ Teaching Hospital - Sargodha",
                "Combined Military Hospital (CMH) Sargodha"
            ],
            "Bahawalpur": [
                "Bahawal Victoria Hospital (Psychiatry Dept) - Bahawalpur",
                "Quaid-e-Azam Medical College Teaching Hospitals - Bahawalpur"
            ],
            "Rahim Yar Khan": [
                "Sheikh Zayed Medical College & Hospital (Psychiatry Dept) - Rahim Yar Khan",
                "DHQ Hospital Rahim Yar Khan"
            ],
            "Sahiwal": [
                "Sahiwal Teaching Hospital (Psychiatry Dept) - Sahiwal",
                "DHQ Hospital Sahiwal"
            ],
            "Sheikhupura": [
                "DHQ Hospital Sheikhupura - Sheikhupura",
                "Punjab Institute of Mental Health (PIMH) - Jail Road, Lahore (nearest specialist centre)"
            ],
            "Gujrat": [
                "DHQ Teaching Hospital Gujrat (Psychiatry Dept) - Gujrat",
                "Shaheed Mohtarma Benazir Bhutto Hospital - Gujrat"
            ],
            "Jhang": [
                "DHQ Hospital Jhang - Jhang",
                "Allied Hospital - Faisalabad (nearest tertiary centre)"
            ],
            "Dera Ghazi Khan": [
                "DHQ Teaching Hospital (Psychiatry Dept) - Dera Ghazi Khan",
                "Nishtar Hospital Psychiatry Department - Multan (nearest tertiary centre)"
            ],
            "Kasur": [
                "DHQ Hospital Kasur - Kasur",
                "Punjab Institute of Mental Health (PIMH) - Jail Road, Lahore (nearest specialist centre)"
            ],
            "Mardan": [
                "Mardan Medical Complex (Psychiatry Dept) - Mardan",
                "Khyber Teaching Hospital - Peshawar (nearest tertiary centre)"
            ],
            "Abbottabad": [
                "Ayub Teaching Hospital (Psychiatry Dept) - Abbottabad",
                "Combined Military Hospital (CMH) Abbottabad"
            ],
            "Swat / Mingora": [
                "Saidu Teaching Hospital (Psychiatry Dept) - Saidu Sharif, Swat",
                "Saidu Group of Teaching Hospitals - Swat"
            ],
            "Kohat": [
                "Kohat Teaching Hospital / KDA Hospital - Kohat",
                "Combined Military Hospital (CMH) Kohat"
            ],
            "Bannu": [
                "Khalifa Gul Nawaz Teaching Hospital - Bannu",
                "Combined Military Hospital (CMH) Bannu"
            ],
            "Dera Ismail Khan": [
                "DHQ Teaching Hospital (Gomal Medical College) - Dera Ismail Khan",
                "Combined Military Hospital (CMH) Dera Ismail Khan"
            ],
            "Mansehra": [
                "Pakistan International Medical College / DHQ Hospital - Mansehra",
                "Ayub Teaching Hospital - Abbottabad (nearest tertiary centre)"
            ],
            "Muzaffarabad (AJK)": [
                "Combined Military Hospital (CMH) Muzaffarabad",
                "Abbas Institute of Medical Sciences (AIMS) Teaching Hospital - Muzaffarabad",
                "Sheikh Khalifa Bin Zayed Al Nahyan Hospital - Muzaffarabad"
            ],
            "Mirpur (AJK)": [
                "Combined Military Hospital (CMH) Mirpur",
                "DHQ Hospital Mirpur - Mirpur, Azad Kashmir"
            ],
            "Gilgit": [
                "District Headquarters Hospital Gilgit - Gilgit",
                "Combined Military Hospital (CMH) Gilgit",
                "Aga Khan Medical Centre Gilgit - Gilgit"
            ],
            "Skardu": [
                "DHQ Hospital Skardu - Skardu, Gilgit-Baltistan",
                "Combined Military Hospital (CMH) Skardu"
            ],
            "Gwadar": [
                "Pak-China Friendship Hospital - Gwadar",
                "DHQ Hospital Gwadar"
            ],
            "Turbat": [
                "Teaching Hospital Turbat (Makran Medical College) - Turbat",
                "Combined Military Hospital (CMH) Turbat"
            ],
            "Khuzdar": [
                "Sheikh Zayed Hospital Khuzdar - Khuzdar",
                "Combined Military Hospital (CMH) Khuzdar"
            ],
            "Zhob": [
                "Sandeman Provincial Hospital - Zhob",
                "Combined Military Hospital (CMH) Zhob"
            ],
            "Other / National Helpline": [
                "Umang Pakistan 24/7 Mental Health Helpline: 0311-7786264 (Free Support)",
                "Taskeen Health Initiative Support Line: 0316-8275336",
                "Rozan Counselling Helpline: 0800-22444"
            ]
        }

        # Distress taxonomy.  "mild" phrases are worth MILD_POINTS, "strong" ones STRONG_POINTS.
        # A trailing "*" means "any word starting with this stem" (overwhelm* -> overwhelmed).
        # Includes common Roman-Urdu phrases because many students type that way.
        self.taxonomy = {
            "Academic Overload": {
                "mild": ["deadline*", "workload", "exams", "exam", "exam stress", "exam pressure", "finals",
                         "viva", "backlog", "low cgpa", "low gpa", "syllabus", "too much to study", "fail*"],
                "strong": ["overwhelm*", "drowning", "cannot keep up", "can't keep up", "cant keep up",
                           "too many assignments", "falling behind", "impossible workload", "buried in"],
            },
            "Imposter Syndrome & Anxiety": {
                "mild": ["anxious", "anxiety", "nervous", "scared", "worried", "worry", "stress*",
                         "embarrassed", "afraid", "overthink*", "tension", "ghabra*", "dar lag*",
                         "pareshan", "parishan"],
                "strong": ["panic*", "worthless", "not good enough", "imposter", "impostor", "stupid",
                           "useless", "hate myself", "i'm a failure", "im a failure", "cannot cope",
                           "can't cope", "cant cope", "breaking down", "breakdown"],
            },
            "Exhaustion & Sleep Deprivation": {
                "mild": ["tired", "drained", "fatigue", "low energy", "no energy", "headache*",
                         "all-nighter", "all nighter", "late night", "skipping meals", "skip meals", "thak*"],
                "strong": ["exhausted", "burnt out", "burned out", "burn out", "burnout", "cannot sleep",
                           "can't sleep", "cant sleep", "insomnia", "no sleep", "not sleeping",
                           "not able to sleep", "sleepless", "physical breakdown", "neend nahi"],
            },
            "Social Isolation": {
                "mild": ["lonely", "alone", "isolated", "withdrawn", "no friends", "disconnect*",
                         "left out", "homesick", "akela", "akeli"],
                "strong": ["nobody understands", "no one understands", "nobody cares", "no one cares",
                           "no one to talk to", "nobody to talk to", "avoiding everyone"],
            },
            "Loss of Motivation": {
                "mild": ["no motivation", "unmotivated", "procrastinat*", "bored", "pointless", "empty",
                         "numb", "can't focus", "cant focus", "cannot focus", "can't concentrate",
                         "cannot concentrate", "no interest", "sad", "udaas", "dil nahi lag*", "mann nahi lag*",
                         "don't care anymore", "dont care anymore"],
                "strong": ["hopeless", "giving up", "give up", "quit", "quitting", "depressed", "depression",
                           "no point", "what's the point", "whats the point", "nothing matters"],
            },
            "Family & Financial Pressure": {
                "mild": ["expectations", "fee", "fees", "financial", "money", "scholarship", "loan",
                         "comparing", "compared", "compare*", "comparison", "burden",
                         "parents expect*", "log kya kahen*"],
                "strong": ["parents pressure", "family pressure", "pressure from my parents",
                           "pressure from parents", "disappoint my parents", "let my parents down",
                           "let my family down", "cannot afford", "can't afford", "cant afford"],
            },
            # ---- Added: topics beyond burnout, so other problems are heard too ----
            "Career & Future Uncertainty": {
                "mild": ["future", "career", "confus*", "uncertain*", "unsure", "not sure what",
                         "don't know what to do", "dont know what to do", "do not know what to do",
                         "no idea what to do", "what to do after", "what next", "after graduation",
                         "after my degree", "after university", "after this degree", "job market",
                         "job hunting", "job search", "find a job", "get a job", "getting a job",
                         "jobs", "placement*", "unemploy*", "higher studies", "direction",
                         "feel lost", "feeling lost", "samajh nahi", "samjh nahi", "pata nahi",
                         "kya karun", "kya karoon", "mustaqbil"],
                "strong": ["no future", "no direction", "dead end", "wasted my degree", "wasted years",
                           "wrong degree", "wrong field", "completely lost", "totally lost",
                           "don't know what i want", "dont know what i want"],
            },
            "Relationships & Personal Issues": {
                "mild": ["breakup", "break up", "broke up", "argument", "argued", "fight with",
                         "fought with", "conflict", "relationship", "roommate", "betray*", "ignored",
                         "rejected", "toxic", "trust issues", "cheated on", "friend* problem*"],
                "strong": ["bullied", "bullying", "harass*", "abus*", "threat*", "blackmail*",
                           "humiliat*"],
            },
            "Grief & Loss": {
                "mild": ["grief", "grieving", "funeral", "bereave*", "miss him", "miss her",
                         "missing my", "inteqal", "wafat"],
                "strong": ["passed away", "died", "death of", "lost my father", "lost my mother",
                           "lost my dad", "lost my mom", "lost my brother", "lost my sister",
                           "lost my friend", "lost my grandfather", "lost my grandmother",
                           "lost someone"],
            },
            "Health Worries": {
                "mild": ["sick", "ill", "illness", "unwell", "health issue*", "health problem*",
                         "medical", "doctor", "pain", "injur*", "surgery", "diagnos*",
                         "not feeling well", "my health", "feeling sick", "bimar"],
                "strong": ["chronic", "cancer", "serious illness", "hospitalized", "hospitalised"],
            },
            "Other Personal Struggles": {
                "mild": ["struggl*", "tough time", "hard time", "going through", "stuck", "problem",
                         "problems", "issue", "issues", "difficult", "difficulty", "trouble",
                         "not okay", "not ok", "not fine", "upset", "feeling down", "feel down",
                         "bad day", "frustrat*", "angry", "irritat*", "guilt*", "ashamed", "shame",
                         "regret*", "lost interest"],
                "strong": ["can't take it", "cant take it", "cannot take it", "can't handle",
                           "cant handle", "cannot handle", "too much for me", "falling apart",
                           "at my limit", "breaking point"],
            },
        }

        self._cat_order = {c: i for i, c in enumerate(self.taxonomy)}

        # Pre-compile every phrase into a regex once
        self._patterns = []  # (category, weight_points, phrase, compiled_regex)
        for category, groups in self.taxonomy.items():
            for strength, points in (("mild", MILD_POINTS), ("strong", STRONG_POINTS)):
                for phrase in groups[strength]:
                    self._patterns.append((category, points, phrase, self._compile(phrase)))
        self._protective_res = [self._compile(p) for p in PROTECTIVE]
        self._crisis_res = [self._compile(p) for p in CRISIS_PHRASES]
        self._safety_res = [self._compile(p) for p in SAFETY_CONCERN_PHRASES]

        # Advice per dimension
        self.dimension_tips = {
            "Academic Overload": [
                "List everything due this week, then pick the top 3 for tomorrow. Everything else can wait.",
                "Study in 25-minute blocks with 5-minute breaks, and stop at a fixed time each night.",
                "If a deadline is unrealistic, email your instructor early and ask for an extension or guidance.",
            ],
            "Imposter Syndrome & Anxiety": [
                "Try slow breathing: inhale for 4 seconds, hold for 4, exhale for 6. Repeat for 2 minutes.",
                "Write down the worry, then one small step you can take on it today.",
                "Avoid comparing your chapter 3 to someone else's chapter 20. Your pace is your own.",
            ],
            "Exhaustion & Sleep Deprivation": [
                "Aim for a fixed sleep and wake time, even on weekends, and keep your phone away from bed.",
                "A 20-minute nap and some daylight or a short walk can restore energy better than another cup of chai.",
                "Don't skip meals, since low food and water intake makes exhaustion and anxiety worse.",
            ],
            "Social Isolation": [
                "Message one friend or classmate today, even something small like asking how their exams are going.",
                "Study with someone (in person or on a call). Company makes work feel lighter.",
                "Talk to a family member, a teacher or a counselor you trust about how you feel.",
            ],
            "Loss of Motivation": [
                "Start with a 5-minute task. Motivation often follows action, not the other way around.",
                "Reward finished tasks with something you enjoy, like chai with friends or a short walk.",
                "Low motivation that lasts for weeks can be a sign of low mood, so it's worth speaking to a counselor.",
            ],
            "Family & Financial Pressure": [
                "Choose one calm moment to tell your family honestly how heavy things feel, and what support would help.",
                "Ask your university's financial aid office about fee instalments, scholarships or need-based support.",
                "Their expectations come from care, but your health matters most, so share it with someone you trust.",
            ],
        }
        self.dimension_tips.update({
            "Career & Future Uncertainty": [
                "Write down 3 things you enjoyed most in your degree and 3 kinds of work that use them. Patterns show up faster on paper.",
                "Talk to 2 seniors or alumni who are 1 to 3 years ahead of you. Ask what their first year after graduation really looked like.",
                "You don't need a 10-year plan. Choose one small experiment for the next 30 days, such as a short course, an internship application or a freelance project.",
                "Visit your university's career office or a faculty mentor. This question is exactly what they are there for.",
            ],
            "Relationships & Personal Issues": [
                "Give yourself permission to feel this. Hurt from people we care about is real, and it takes time.",
                "If you can, talk it through with one person you trust before replying to anyone in the heat of the moment.",
                "If someone is bullying, harassing, threatening or blackmailing you, it is not your fault. Keep screenshots, tell a trusted adult and report it to your university's harassment committee (for online blackmail, the FIA Cyber Crime helpline is 1991).",
            ],
            "Grief & Loss": [
                "There is no 'right' way or timeline to grieve. Rest, tears, silence and talking are all okay.",
                "Keep small routines going (a meal, a walk, sleep at a regular time). They give your mind something steady to hold.",
                "Share your memories with someone who knew them. Grief feels lighter when it is shared. Please also consider a counselor if it feels too heavy.",
            ],
            "Health Worries": [
                "Please don't ignore symptoms. A visit to a doctor or your university's health centre is a strong first step.",
                "Write down your symptoms and questions before the appointment so nothing gets forgotten.",
                "Talk to your instructors early about health-related absences or extensions. Most will understand.",
            ],
            "Other Personal Struggles": [
                "Try writing down what is on your mind, even messily. Seeing it on paper often makes it smaller.",
                "Pick just one small thing you can do today and let the rest wait.",
                "Tell one person you trust, even in one line like 'I'm having a hard time'. You don't have to explain everything.",
            ],
        })
        self.dimension_questions = {
            "Academic Overload": "Which deadline or exam is weighing on you the most right now?",
            "Imposter Syndrome & Anxiety": "When do the worried thoughts tend to hit hardest, such as at night or before a paper?",
            "Exhaustion & Sleep Deprivation": "How many hours of sleep have you been getting on average this week?",
            "Social Isolation": "Is there anyone, like a friend, sibling or teacher, you feel even slightly comfortable talking to?",
            "Loss of Motivation": "How long have you been feeling this way?",
            "Family & Financial Pressure": "Is it more the expectations at home, or worry about money and fees?",
        }
        self.dimension_questions.update({
            "Career & Future Uncertainty": "What feels most uncertain right now: finding a job, choosing between a job and further study, or not being sure what you even want?",
            "Relationships & Personal Issues": "Would you like to tell me what happened, or who this is about? Only share what feels okay.",
            "Grief & Loss": "Would you like to tell me about them, or how you've been coping since?",
            "Health Worries": "How long has this been going on, and have you been able to see a doctor?",
            "Other Personal Struggles": "What has been weighing on you the most lately?",
        })
        self.dimension_openers = {
            "Academic Overload": [
                "That sounds like a really heavy academic load.",
                "Carrying that much work at once would stretch anyone.",
            ],
            "Imposter Syndrome & Anxiety": [
                "It sounds like worry and self-doubt are taking up a lot of your headspace.",
                "Feeling anxious or not good enough is more common among students than people admit.",
            ],
            "Exhaustion & Sleep Deprivation": [
                "It sounds like your body and mind are running on empty.",
                "Being this drained is your body telling you it needs rest.",
            ],
            "Social Isolation": [
                "Feeling alone with all this is hard, and I'm glad you're talking about it.",
                "Being disconnected from people can make stress feel much heavier.",
            ],
            "Loss of Motivation": [
                "It sounds like the spark has gone out lately, and that's exhausting in its own way.",
                "Losing motivation can be a sign that you've been pushing yourself too hard for too long.",
            ],
            "Family & Financial Pressure": [
                "Carrying family expectations, comparisons or money worries on top of studies is a lot.",
                "Pressure from home can weigh heavily, especially when you care about not letting anyone down.",
            ],
        }
        self.dimension_openers.update({
            "Career & Future Uncertainty": [
                "Feeling unsure about what comes after graduation is one of the most common things final-year students go through, and it says nothing bad about you.",
                "You've spent years working towards this point, so of course the next step feels big. Not having every answer yet is completely normal.",
            ],
            "Relationships & Personal Issues": [
                "That sounds painful, and I'm sorry you're dealing with it.",
                "Problems with people we care about can hurt more than any exam. Thank you for trusting me with this.",
            ],
            "Grief & Loss": [
                "I'm so sorry for your loss. Thank you for telling me.",
                "Losing someone is one of the hardest things there is, and it makes sense that studies feel heavy right now.",
            ],
            "Health Worries": [
                "I'm sorry you're not feeling well. Health worries make everything else harder.",
                "That sounds stressful, especially on top of student life.",
            ],
            "Other Personal Struggles": [
                "I'm sorry you're going through a hard time. I'm glad you said it out loud.",
                "That sounds really difficult, and I'm here to listen.",
            ],
        })

        # Short names (used when a second theme is mentioned) and a reassuring line per theme
        self.dimension_short = {
            "Academic Overload": "academic pressure",
            "Imposter Syndrome & Anxiety": "worry and self-doubt",
            "Exhaustion & Sleep Deprivation": "exhaustion",
            "Social Isolation": "loneliness",
            "Loss of Motivation": "low motivation",
            "Family & Financial Pressure": "family or money pressure",
            "Career & Future Uncertainty": "worry about the future",
            "Relationships & Personal Issues": "difficulty with people close to you",
            "Grief & Loss": "grief",
            "Health Worries": "health worries",
            "Other Personal Struggles": "a lot on your plate",
        }
        # Deeper follow-ups, used when the same theme comes up again (so the bot doesn't repeat itself)
        self.dimension_followups = {
            "Career & Future Uncertainty": [
                "If things went reasonably well a year from now, what would your life look like?",
                "Is the pressure mostly coming from yourself, your family, or comparing with classmates?",
            ],
        }
        self.generic_followups = [
            "Thank you for explaining. What part of this feels the hardest to carry?",
            "If you could change just one thing about this situation, what would it be?",
            "What has helped you get through difficult times before?",
        ]
        self.dimension_comfort = {
            "Career & Future Uncertainty": "You don't have to solve your whole future today. Clarity usually comes step by step, not all at once.",
            "Relationships & Personal Issues": "Your feelings about this are valid, and you don't have to sort them out alone.",
            "Grief & Loss": "There is no timeline for grief, and you don't have to be 'strong' with me.",
            "Health Worries": "Taking care of your health is not a distraction from your studies. It comes first.",
            "Other Personal Struggles": "Even if it's hard to put into words, you're not a burden for needing to talk about it.",
        }

        # Condition ladder: (min_score, label, emoji, colour, meaning, steps)
        self.conditions = [
            (0, "Doing Well", "🟢", "#10b981",
             "I'm not seeing significant signs of burnout in what you've shared.",
             ["Keep your sleep, meals and breaks consistent.",
              "Check in with yourself once a week, because burnout builds slowly."]),
            (CONCERN_FLOOR - 2, "Something on Your Mind", "💭", "#0ea5e9",
             "Overall you seem okay, but something is weighing on you. It's worth talking it through rather than carrying it quietly.",
             ["Write down what's on your mind, even in rough words.",
              "Share it with one person you trust, such as a friend, family member or mentor."]),
            (12, "Mild Stress", "🟡", "#eab308",
             "This looks like normal student pressure. It's manageable but worth keeping an eye on.",
             ["Plan tomorrow in 25-minute study blocks with short breaks.",
              "Protect 7 to 8 hours of sleep, especially before exams."]),
            (30, "Early Burnout Signs", "🟠", "#f97316",
             "Stress is starting to pile up. These are early burnout signals, and this is the best time to act.",
             ["Drop or postpone one non-essential commitment this week.",
              "Tell a friend, family member or teacher how you're feeling instead of carrying it silently.",
              "Schedule one proper rest block each day with no studying and no screens."]),
            (42, "Moderate Burnout", "🔴", "#ef4444",
             "You seem to be under sustained strain that is affecting your energy and mood.",
             ["Book a session with your university counselor or a psychologist.",
              "Talk to your instructors about extensions or a lighter workload.",
              "Keep a fixed sleep and wake time for the next 7 days."]),
            (HIGH_THRESHOLD, "Severe Burnout Risk", "🚨", "#be123c",
             "What you describe suggests significant distress, and professional support is strongly recommended.",
             ["Please speak with a mental health professional soon. You don't have to wait for things to get worse.",
              "Share how you're feeling with someone you trust today.",
              "Pause non-essential academic tasks where possible until you have support."]),
        ]
        self.crisis_condition = (
            100, "Crisis: Immediate Support Needed", "🆘", "#7f1d1d",
            "You've mentioned thoughts of harming yourself or not wanting to live. Your safety comes first.",
            ["Contact someone you trust right now and ask them to stay with you.",
             "Call Umang Pakistan (0311-7786264), or emergency services (Edhi 115 / Rescue 1122) if you might act on these thoughts.",
             "Put distance between yourself and anything you could use to hurt yourself."],
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _compile(phrase: str):
        stem = phrase.endswith("*")
        core = re.escape(phrase.rstrip("*"))
        core = core.replace(r"\ ", r"\s+")
        return re.compile(r"(?<![\w'])" + core + (r"\w*" if stem else r"(?![\w'])"), re.I)

    @staticmethod
    def _preceding_tokens(text: str, pos: int, n: int):
        return re.findall(r"[a-z']+", text[:pos].lower())[-n:]

    def get_nearby_hospitals(self, city: str) -> list:
        return self.pakistan_hospitals.get(city, self.pakistan_hospitals["Other / National Helpline"])

    def get_helplines(self) -> list:
        return self.pakistan_hospitals["Other / National Helpline"]

    def _condition_tuple(self, score: float, crisis: bool):
        if crisis:
            return self.crisis_condition
        chosen = self.conditions[0]
        for row in self.conditions:
            if score >= row[0]:
                chosen = row
        return chosen

    @staticmethod
    def risk_level_for(score: float, crisis: bool = False) -> str:
        if crisis or score >= HIGH_THRESHOLD:
            return "High Risk"
        if score >= MODERATE_THRESHOLD:
            return "Moderate Risk"
        return "Low Risk"

    # ------------------------------------------------------------------
    # single-message analysis
    # ------------------------------------------------------------------
    def analyze_text(self, text: str) -> dict:
        empty = {
            "sentiment_score": 0.0, "risk_score": 0.0, "risk_level": "Low Risk",
            "detected_categories": [], "flags": [], "category_points": {},
            "crisis": False, "informative": False, "positive": False, "safety_concern": False,
        }
        if not text or not isinstance(text, str) or not text.strip():
            return empty

        lower = text.lower()
        compound = self.sia.polarity_scores(text)["compound"]

        crisis = any(r.search(lower) for r in self._crisis_res)

        # Collect phrase matches, keeping the longest non-overlapping ones
        raw = []
        for category, points, phrase, rx in self._patterns:
            for m in rx.finditer(lower):
                raw.append((m.start(), m.end(), category, points, phrase))
        raw.sort(key=lambda x: (x[0], -(x[1] - x[0])))

        accepted, last_end = [], -1
        for start, end, category, points, phrase in raw:
            if start < last_end:
                continue
            prev = self._preceding_tokens(lower, start, 3)
            nxt = re.findall(r"[a-z']+", lower[end:])[:2]
            negated = any(t in NEGATORS for t in prev)                      # "not tired"
            if not negated and "nahi" not in phrase:                         # "tension nahi hai"
                negated = any(t in URDU_POST_NEGATORS for t in nxt)
            if negated:
                last_end = end
                continue
            boost = INTENSIFIER_BOOST if any(t in INTENSIFIERS for t in prev[-2:]) else 1.0
            accepted.append((category, points * boost, phrase))
            last_end = end

        category_points = {}
        for category, pts, _ in accepted:
            category_points[category] = category_points.get(category, 0.0) + pts
        flags = sorted({p.rstrip("*") for _, _, p in accepted})

        protective_hits = sum(1 for r in self._protective_res if r.search(lower))

        positive = bool(POSITIVE_RE.search(lower)) or protective_hits > 0
        sentiment_part = max(0.0, -compound) * 20.0
        keyword_part = min(sum(category_points.values()), 60.0)
        breadth_part = 6.0 * max(0, len(category_points) - 1)
        protective_part = min(16.0, 8.0 * protective_hits)

        risk = sentiment_part + keyword_part + breadth_part - protective_part
        if not accepted:
            risk = min(risk, 25.0)      # sad-sounding but no known stress themes
        else:
            risk = max(risk, CONCERN_FLOOR)   # a real concern is never scored as "Doing Well"
        if crisis:
            risk = max(risk, 85.0)
        risk = round(max(0.0, min(risk, 100.0)), 1)

        smalltalk = bool(GREETING_RE.match(text)) or (
            bool(THANKS_RE.search(lower)) and not accepted and len(lower.split()) <= 6)

        return {
            "sentiment_score": round(compound, 3),
            "risk_score": risk,
            "risk_level": self.risk_level_for(risk, crisis),
            "detected_categories": sorted(category_points, key=lambda c: (-category_points[c], self._cat_order[c])),
            "flags": flags,
            "category_points": {k: round(v, 1) for k, v in category_points.items()},
            "crisis": crisis,
            "positive": positive,
            "safety_concern": any(r.search(lower) for r in self._safety_res),
            "informative": (not smalltalk) and (bool(accepted) or abs(compound) >= 0.3 or crisis or positive),
        }

    # ------------------------------------------------------------------
    # whole-conversation assessment ("your condition")
    # ------------------------------------------------------------------
    def assess_session(self, analyses: list) -> dict:
        """Combine every analysed user message into one overall condition reading."""
        crisis = any(a.get("crisis") for a in analyses)
        infos = [a for a in analyses if a.get("informative")]

        if not infos:
            return {
                "no_data": True, "label": "Not enough information yet", "emoji": "💬",
                "color": "#64748b", "meaning": "Tell me how you've been feeling and I'll give you a reading.",
                "score": 0.0, "risk_level": "Low Risk", "crisis": False, "trend": "new",
                "trend_text": "", "profile": {}, "top_dimensions": [], "steps": [],
            }

        window = infos[-5:]                                  # recent messages matter most
        weights = list(range(1, len(window) + 1))
        wavg = sum(w * a["risk_score"] for w, a in zip(weights, window)) / sum(weights)
        peak = max(a["risk_score"] for a in window)
        score = max(wavg, 0.85 * peak)                       # one bad moment isn't diluted away
        if crisis:
            score = max(score, 85.0)
        score = round(min(score, 100.0), 1)

        # Trend
        scores = [a["risk_score"] for a in infos]
        if len(scores) >= 2:
            recent = sum(scores[-2:]) / len(scores[-2:])
            earlier_pool = scores[:-2][-2:] or scores[:1]
            earlier = sum(earlier_pool) / len(earlier_pool)
            diff = recent - earlier
            trend = "rising" if diff > 8 else "improving" if diff < -8 else "stable"
        else:
            trend = "new"
        trend_text = {
            "rising": "Rising: your stress seems to be building during this conversation.",
            "improving": "Improving: things sound lighter than earlier.",
            "stable": "Stable: no big change so far.",
            "new": "",
        }[trend]

        # Stress profile across the whole conversation (0-100 per dimension)
        profile = {}
        for a in infos:
            for cat, pts in a.get("category_points", {}).items():
                profile[cat] = profile.get(cat, 0.0) + pts
        profile = {c: round(min(100.0, v * 3), 0) for c, v in profile.items() if v > 0}
        profile = dict(sorted(profile.items(), key=lambda kv: (-kv[1], self._cat_order[kv[0]])))
        top_dims = list(profile)[:2]

        _, label, emoji, color, meaning, steps = self._condition_tuple(score, crisis)
        if not crisis and top_dims and top_dims[0] in LIFE_DIMENSIONS:
            meaning = LIFE_MEANING.get(label, meaning)
            label = LIFE_LABELS.get(label, label)
        steps = list(steps)
        if not crisis and top_dims:
            steps.append(self.dimension_tips[top_dims[0]][0])

        return {
            "no_data": False, "label": label, "emoji": emoji, "color": color, "meaning": meaning,
            "score": score, "risk_level": self.risk_level_for(score, crisis), "crisis": crisis,
            "trend": trend, "trend_text": trend_text, "profile": profile,
            "top_dimensions": top_dims, "steps": steps,
        }

    # ------------------------------------------------------------------
    # chat reply
    # ------------------------------------------------------------------
    def generate_chat_response(self, user_text: str, city: str, previous_analyses: list = None,
                               history: list = None, use_llm: bool = True) -> dict:
        """history = earlier chat messages [{"role": ..., "content": ...}] (optional, used by the
        LLM layer). Without an API key, or on any LLM error, the built-in rule-based reply is used."""
        previous_analyses = previous_analyses or []
        analysis = self.analyze_text(user_text)
        condition = self.assess_session(previous_analyses + [analysis])
        hospitals = self.get_nearby_hospitals(city)
        turn = len(previous_analyses)

        show_support = (condition["risk_level"] in ("Moderate Risk", "High Risk") or condition["crisis"]
                        or analysis["safety_concern"])
        reply, engine = None, "rules"

        # Crisis replies are ALWAYS the fixed safety message, never LLM-generated.
        if use_llm and not analysis["crisis"] and not analysis["safety_concern"] and analysis["informative"]:
            try:
                from llm_support import llm_reply
                text = llm_reply(history or [], user_text, analysis, condition)
                if text:
                    reply = text + "\n\n" + self._condition_line(condition)
                    engine = "llm"
            except Exception:
                reply = None
        if reply is None:
            reply = self._compose_reply(user_text, analysis, condition, turn, previous_analyses)

        return {
            "bot_reply": reply,
            "analysis": analysis,
            "condition": condition,
            "hospitals": hospitals,
            "show_support": show_support,
            "engine": engine,
        }

    def _condition_line(self, c: dict) -> str:
        line = f"**Where you stand right now:** {c['emoji']} **{c['label']}**. {c['meaning']}"
        if c["trend_text"] and c["trend"] in ("rising", "improving"):
            line += f"\n\n*{c['trend_text']}*"
        return line

    def _compose_reply(self, text: str, analysis: dict, c: dict, turn: int, previous: list = None) -> str:
        previous = previous or []
        # 1. Crisis: calm, direct, no questions
        if analysis["crisis"]:
            return (
                "I'm really glad you told me, and I'm taking what you said seriously. "
                "You deserve support right now, and you don't have to go through this alone.\n\n"
                "- **Reach out to someone you trust right now**, such as a family member, friend or teacher, and ask them to stay with you.\n"
                "- **Call Umang Pakistan on 0311-7786264**, or emergency services (**Edhi 115 / Rescue 1122**) if you think you might act on these thoughts.\n"
                "- If there's anything nearby you could use to hurt yourself, put some distance between you and it.\n\n"
                "I've listed hospitals and helplines near you below."
            )

        informative = analysis["informative"]
        lower = text.lower()

        # 1b. Someone is bullying / harassing / blackmailing the student: safety-focused reply
        if analysis.get("safety_concern"):
            return (
                "I'm really sorry this is happening to you. **It is not your fault, and you deserve to feel safe.**\n\n"
                "- **Tell someone you trust today**, such as a family member, teacher or close friend, so you're not handling this alone.\n"
                "- **Keep evidence**: screenshots, messages, dates. Don't delete anything, and don't give in to demands or pay anyone.\n"
                "- **Report it**: to your university's harassment / anti-bullying committee, your dean or proctor. "
                "For online blackmail or threats, the FIA Cyber Crime helpline is 1991. If you are in immediate danger, call police (15) or Rescue 1122.\n\n"
                "Are you safe right now, and is there someone you can tell today? "
                "I've listed counseling and support options near you below.")

        # 2. Small talk
        if not informative and GREETING_RE.match(text):
            return ("Hello! I'm here to listen. Tell me how your studies and life have been lately. "
                    "As we talk, I'll also tell you where you stand, meaning your stress and burnout level, "
                    "and suggest what could help.")
        if not informative and THANKS_RE.search(lower):
            return ("You're very welcome. Keep an eye on your sleep, meals and breaks, "
                    "and come back any time things feel heavy.")

        # 3. Asking for tips
        if TIPS_RE.search(lower) and not c["no_data"]:
            dim = c["top_dimensions"][0] if c["top_dimensions"] else None
            tips = self.dimension_tips[dim] if dim else [
                "Plan tomorrow in 25-minute study blocks with short breaks.",
                "Keep a fixed sleep time and don't skip meals.",
                "Tell one person you trust how you've been feeling.",
            ]
            focus = f" for **{dim}**" if dim else ""
            return (f"Here are some practical steps{focus}:\n\n"
                    + "\n".join(f"- {t}" for t in tips)
                    + f"\n\n{self._condition_line(c)}")

        # 4. Nothing meaningful to analyse (short answers like "yes", "idk", "nothing")
        if not informative:
            if turn >= 1:
                nudges = [
                    "That's okay, there's no pressure to have it all figured out. Would it help to start with "
                    "whatever feels heaviest: your studies, people around you, your health, or what comes after university?",
                    "Take your time. Even one sentence about what's been on your mind lately is enough to start with.",
                ]
                return nudges[turn % len(nudges)]
            return ("Could you tell me a bit more about how your studies, sleep and mood have been this week? "
                    "The more you share, the better I can tell you where you stand.")

        # 5. Supportive, personalised reply
        dims = list(analysis["detected_categories"]) or list(c["top_dimensions"])
        dim = dims[0] if dims else None
        level = c["risk_level"]
        parts = []

        # how many times has this theme already come up? (avoids repeating the same reply)
        rep = sum(1 for a in previous if dim and dim in a.get("detected_categories", []))

        # 5a. Acknowledge the good parts first, then validate the concern
        if analysis.get("positive") and dim and rep == 0:
            parts.append("It's good to hear that parts of your life are going well, and it's still completely "
                         "okay to feel unsettled about the rest.")

        # 5b. Empathy: opener + comfort for the main theme
        if dim:
            openers = self.dimension_openers[dim]
            if rep >= 1:
                parts.append("Thank you for explaining that. " + openers[rep % len(openers)])
            else:
                parts.append(openers[turn % len(openers)])
                if dim in self.dimension_comfort:
                    parts.append(self.dimension_comfort[dim])
            if len(dims) > 1:
                parts.append(f"I'm also hearing some {self.dimension_short[dims[1]]} in what you've shared, "
                             "and we can look at that too if you'd like.")
        elif c["label"] == "Doing Well":
            parts.append("That's good to hear, and thank you for sharing it with me.")
        else:
            parts.append("That sounds like a lot to carry, and I'm glad you said it out loud.")

        # 5c. Where they stand
        parts.append(self._condition_line(c))

        # 5d. Genuinely doing well: no advice needed
        if level == "Low Risk" and c["label"] == "Doing Well":
            parts.append("Keep doing what's working: regular breaks, enough sleep and staying connected with people.")
            return "\n\n".join(parts)

        # 5e. Practical help
        if dim:
            pool = self.dimension_tips[dim]
            start = (2 * rep) % len(pool)
            tips = (pool + pool)[start:start + 2]          # new advice each time the theme returns
        else:
            tips = ["Take a short break and a few slow breaths.",
                    "Write down what is on your mind, then pick one small step for today."]
        if level == "Low Risk" and rep >= 1:
            tips = tips[:1]
        parts.append("**What can help:**\n" + "\n".join(f"- {t}" for t in tips))

        # 5f. Escalate support or ask one gentle follow-up question
        if level == "High Risk":
            parts.append(
                "I'd really encourage you to talk to a counselor or mental health professional soon. "
                "I've put support options for your city below. Is there someone you trust you could talk to today?")
        else:
            if level == "Moderate Risk":
                parts.append("If this keeps up, speaking to a counselor can help. I've added support options below.")
            if rep >= 1:
                follow = (self.dimension_followups.get(dim, []) + self.generic_followups)
                question = follow[(rep - 1) % len(follow)]
            elif dim:
                question = self.dimension_questions[dim]
            else:
                question = "Would you like to tell me more about what's been happening?"
            parts.append(question)
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # dashboard
    # ------------------------------------------------------------------
    def process_dataframe(self, df: pd.DataFrame, text_col: str = "journal_entry") -> pd.DataFrame:
        out = df.copy()
        results = out[text_col].apply(self.analyze_text)
        out["sentiment_score"] = results.apply(lambda r: r["sentiment_score"])
        out["risk_score"] = results.apply(lambda r: r["risk_score"])
        out["risk_level"] = results.apply(lambda r: r["risk_level"])
        out["condition"] = results.apply(lambda r: self._condition_tuple(r["risk_score"], r["crisis"])[1])
        out["distress_dimensions"] = results.apply(lambda r: ", ".join(r["detected_categories"]))
        return out
