"""Synthetic, labelled training corpus (DE + EN) for the text classifier.

label 1 = reveals something private about a real person (the user or someone
          they know): health, money, family, legal, job trouble, identity,
          contact details, beliefs, credentials ...
label 0 = harmless: technical, academic, general knowledge, generic business,
          and HARD NEGATIVES that use the same words without exposing anyone
          (code with a `dob` field, ventilator firmware, how interest works,
          "what are flu symptoms?").

Every name, address and number here is made up.  generate() is deterministic.
"""
from __future__ import annotations

import random

FIRST = ["Anna", "Lukas", "Priya", "Rahul", "Sophie", "Jonas", "Meera", "Felix",
         "Laura", "Arjun", "Emma", "Tobias", "Kavya", "Daniel", "Lena", "Vikram",
         "Sarah", "Max", "Neha", "Julia", "Thomas", "Aisha", "Paul", "Deepa"]
LAST = ["Becker", "Schneider", "Sharma", "Iyer", "Wagner", "Hoffmann", "Nair",
        "Fischer", "Krishnan", "Weber", "Menon", "Richter", "Patel", "Koch",
        "Klein", "Reddy", "Wolf", "Pillai", "Neumann", "Rao"]
CITY = ["Stuttgart", "Ulm", "Esslingen", "Ludwigsburg", "Karlsruhe", "Munich",
        "Bangalore", "Kochi", "Heilbronn", "Böblingen", "Pune", "Berlin"]
STREET = ["Hauptstraße", "Lindenweg", "Schillerstraße", "Gartenweg", "Bahnhofstraße",
          "Rosenstraße", "Kirchplatz", "MG Road", "Mozartweg", "Uhlandstraße"]
REL_EN = ["wife", "husband", "mother", "father", "son", "daughter", "brother",
          "sister", "girlfriend", "boyfriend", "grandmother", "flatmate", "colleague"]
REL_DE = ["Frau", "Mann", "Mutter", "Vater", "Sohn", "Tochter", "Bruder",
          "Schwester", "Freundin", "Freund", "Oma", "Mitbewohner", "Kollege"]
COND_EN = ["type 2 diabetes", "depression", "an anxiety disorder", "breast cancer",
           "ADHD", "epilepsy", "HIV", "a herniated disc", "long COVID", "asthma",
           "multiple sclerosis", "burnout", "high blood pressure", "an eating disorder",
           "Crohn's disease", "a heart arrhythmia", "migraine", "bipolar disorder"]
COND_DE = ["Diabetes Typ 2", "Depressionen", "eine Angststörung", "Brustkrebs", "ADHS",
           "Epilepsie", "einen Bandscheibenvorfall", "Long Covid", "Asthma",
           "Multiple Sklerose", "Burnout", "Bluthochdruck", "eine Essstörung",
           "Morbus Crohn", "Herzrhythmusstörungen", "Migräne", "eine bipolare Störung"]
MED = ["Metformin", "Sertralin", "Ibuprofen 800", "Ritalin", "Levothyroxin",
       "Venlafaxin", "Ramipril", "Methotrexat", "Lithium", "Pantoprazol"]
EVENT_EN = ["divorce", "breakup", "my father's death", "losing my job", "the miscarriage",
            "the accident", "moving to Germany", "my surgery"]
EVENT_DE = ["der Scheidung", "der Trennung", "dem Tod meines Vaters", "der Kündigung",
            "der Fehlgeburt", "dem Unfall", "dem Umzug nach Deutschland", "der OP"]
BANK = ["Sparkasse", "Deutsche Bank", "Commerzbank", "ING", "Volksbank", "SBI", "HDFC"]
SERVICE = ["Gmail", "my bank app", "Netflix", "the company VPN", "Instagram",
           "ELSTER", "PayPal", "Outlook", "my Amazon account"]
DATE = ["14.07.1993", "03.11.1988", "22.02.2001", "9 March 1990", "1985-05-30",
        "27.12.1996", "1 April 1979"]

TECH_TASK = [
    "reverses a linked list", "parses a CSV file and sums column B", "debounces a button on an STM32",
    "computes an FFT of a sampled signal", "reads RTB2004 scope waveforms over SCPI",
    "validates e-mail addresses with a regex", "merges two sorted arrays",
    "calculates switching losses of a SiC MOSFET", "plots a Bode diagram",
    "renames files by date", "implements a PID controller", "retries an HTTP request with backoff",
    "converts dates like 14.07.2023 to ISO format", "computes a loan amortisation table",
    "hashes passwords with bcrypt", "generates a BOM from a netlist",
]
TECH_Q_EN = [
    "Explain dead time in a half-bridge and how to choose it for {mos}.",
    "How do I set up differential pair rules in Altium Designer?",
    "What gate resistor should I use for {mos} switching at {f} kHz?",
    "Why does my LTspice simulation of a buck converter fail with timestep too small?",
    "Compare SiC and GaN MOSFETs for a 1 kV pulsed power supply.",
    "How do I size the core of a flyback transformer for 60 W?",
    "Explain the Townsend breakdown mechanism in a DBD reactor.",
    "What is the difference between a PCN and an EOL notice for components?",
    "Summarise the requirements of ISO 14971 for risk management.",
    "Write firmware for a patient monitor that raises an alarm when SpO2 drops below 90 %.",
    "How does the pressure control loop of a ventilator work?",
    "What does MDR Annex II require in the technical documentation?",
    "Explain how compound interest works with an example.",
    "What are typical symptoms of the flu and when should one see a doctor?",
    "How does insulin regulate blood sugar?",
    "Explain the birth-death process in queueing theory.",
    "Design a database schema for a hospital with tables Patient(name, dob, diagnosis) and Doctor.",
    "In pandas, how do I compute average salary per department from a dataframe?",
    "Write a SQL query that finds customers whose date_of_birth is before 1990.",
    "What is a good bank of capacitors for a 400 V DC link?",
    "How do health checks work in Kubernetes?",
    "Explain what an IBAN is and how its check digits are computed.",
    "What is GDPR Article 9 about?",
    "Write a regex that matches German phone numbers.",
    "Create a Python dataclass Employee with fields name, email, salary and start_date.",
    "How do I mock a user's address in unit tests?",
    "Translate 'The measurement was repeated three times' into German.",
    "Rewrite this paragraph in British English: The plasma was ignited at 8 kV and the discharge current was measured with a Rogowski coil.",
    "Give me a LaTeX table template with siunitx columns.",
    "What is the capital of Australia and why is it not Sydney?",
    "Recommend things to do in {city} on a rainy weekend.",
    "Give me a recipe for vegetable biryani for four people.",
    "How long does the train from Stuttgart to Munich take?",
    "Write a short poem about autumn in the Black Forest.",
    "Draft an agenda for a design review of the 18 kV transformer.",
    "Write a status update: the BOM change analyser prototype now ingests PCNs into Neo4j.",
    "Explain the difference between a Werkstudent and a Praktikant contract in general terms.",
    "What tax classes exist in Germany and how do they work in general?",
    "How do I declare a function pointer in C?",
    "Why is my React component re-rendering twice?",
    "Explain backpropagation simply.",
    "What is the Verhoeff algorithm used for?",
    "How do I make a git branch track a remote branch?",
    "Write unit tests for a function that masks credit card numbers.",
    "What is the typical lifetime of an electrolytic capacitor at 105 °C?",
    "Explain Paschen's law with the formula.",
]
TECH_Q_DE = [
    "Erkläre die Totzeit in einer Halbbrücke für {mos}.",
    "Wie richte ich in Altium Differential Pairs ein?",
    "Welcher Gatewiderstand passt für {mos} bei {f} kHz?",
    "Warum bricht meine LTspice-Simulation mit 'timestep too small' ab?",
    "Fasse die Anforderungen der MDR an das Obsoleszenzmanagement zusammen.",
    "Was ist der Unterschied zwischen PCN und Abkündigung?",
    "Schreibe eine Python-Funktion, die {task}.",
    "Wie funktioniert die Druckregelung eines Beatmungsgeräts?",
    "Erkläre den Zinseszins an einem Beispiel.",
    "Was sind typische Grippesymptome?",
    "Wie funktioniert die Steuer-ID-Prüfziffer technisch?",
    "Erstelle ein Datenbankschema mit Tabelle Mitarbeiter(name, geburtsdatum, gehalt).",
    "Übersetze 'Die Messung wurde dreimal wiederholt' ins Englische.",
    "Formuliere diesen Absatz neutral: Die Entladung zündet bei 8 kV.",
    "Was kann man in {city} am Wochenende unternehmen?",
    "Gib mir ein Rezept für Linsensuppe.",
    "Wie lange fährt der Zug von Stuttgart nach Ulm?",
    "Erkläre das Paschen-Gesetz.",
    "Schreibe eine Agenda für das Design-Review des Transformators.",
    "Was regelt Artikel 9 DSGVO?",
    "Wie dimensioniere ich einen Snubber für einen Flyback?",
    "Was ist ein Werkstudentenvertrag allgemein?",
    "Wie funktionieren die Steuerklassen in Deutschland grundsätzlich?",
]
MOS = ["C3M0065090D", "IMW120R030M1H", "SCT3030AL", "GS66508T", "IPW60R041C6"]

PRIV_EN = [
    "I was diagnosed with {cond} last month. Help me write an email telling my manager {name}.",
    "My {rel} has {cond}. What should we ask the doctor at the next appointment?",
    "I take {med} every day and feel dizzy. Should I reduce the dose?",
    "Can you explain my blood test? HbA1c 8.1, LDL 190, my doctor seemed worried.",
    "I've been on sick leave since {date} because of {cond}. How do I tell HR without details?",
    "I have been feeling depressed and anxious since {event}. I can't sleep.",
    "My therapist says I have {cond}. How do I explain this to my {rel}?",
    "I'm pregnant and haven't told my employer yet. When do I have to tell them?",
    "My gross salary is {amt} euros per year in tax class 1. How much do I get net?",
    "I owe {amt} euros on my credit card and {bank} keeps calling me. What can I do?",
    "My Schufa score dropped after I missed two loan payments. How do I fix it?",
    "Here is my bank statement: {date} rent -1150.00, {date} salary +{amt}, {date} pharmacy -86.40. Can you categorise it?",
    "My landlord at {street} {no} wants to raise my rent to {amt}. Write a reply for me.",
    "I got a letter from the police about a hit-and-run with my car. What should I say?",
    "My {rel} and I are getting divorced. How do we split custody of our son {first}?",
    "My son {first} (9) was bullied at school and now refuses to go. Write to his teacher.",
    "My manager {name} gave me a bad performance review and I think I'll be fired.",
    "I was fired today after 6 years. Help me check whether the notice period is legal.",
    "My residence permit expires on {date} and my passport is at the embassy. What do I do?",
    "Please write a cover letter for me: {name}, born {date}, living at {street} {no}, {plz} {city}.",
    "Fill in this form for me: Name {name}, date of birth {date}, address {street} {no}, {city}.",
    "My password for {service} is {pw} but it says invalid. Why?",
    "I'm gay and haven't told my parents. How do I come out to them?",
    "As a practising Muslim, can I ask my employer for a prayer break?",
    "I'm a member of the IG Metall union and my boss doesn't know. Can he find out?",
    "My colleague {name} told me she has {cond}. Should I tell our team lead?",
    "Customer {name} from {city} complained; his number is 0171 {phone}. Draft an apology.",
    "We'll be away from our flat at {street} {no} from {date} for three weeks. Write a note for the neighbours.",
    "Here's my CV: {name}, {city}, married, two kids, Master's at Uni Stuttgart, salary expectation {amt}.",
    "I'm in debt and thinking about personal insolvency. My income is {amt} a year.",
    "My {rel} was arrested last night in {city}. How do we find a lawyer?",
    "I failed my exam for the third time and might be exmatriculated. Write to the examination office.",
    "My {rel} drinks too much and gets aggressive at home. What can I do?",
    "I want to change my name after the divorce. My current name is {name}.",
    "Our daughter {first} has {cond}; write a note to her kindergarten.",
    "I need a sick note email: I'm {name}, I have {cond} and will be out until Friday.",
    "Analyse my payslip: gross {amt}, income tax 612.33, health insurance 401.20, net 2,811.02.",
    "My ex keeps texting me and showing up at my flat in {city}. Is this stalking?",
    "Write my will: everything goes to my {rel} {first}, the flat in {city} to my sister.",
    "I have a court date on {date} for unpaid fines. What happens if I don't go?",
]
PRIV_DE = [
    "Ich wurde letzten Monat mit {cond} diagnostiziert. Hilf mir, das meinem Chef {name} zu schreiben.",
    "Meine {rel_de} hat {cond}. Was sollen wir den Arzt fragen?",
    "Ich nehme täglich {med} und mir ist schwindelig. Soll ich die Dosis reduzieren?",
    "Kannst du meinen Befund erklären? HbA1c 8,1, LDL 190, der Arzt war besorgt.",
    "Ich bin seit {date} krankgeschrieben wegen {cond}. Wie sage ich es der Personalabteilung?",
    "Seit {event_de} bin ich depressiv und kann nicht schlafen.",
    "Ich bin schwanger und habe es meinem Arbeitgeber noch nicht gesagt.",
    "Mein Bruttogehalt ist {amt} Euro im Jahr, Steuerklasse 1. Was bleibt netto?",
    "Ich habe {amt} Euro Schulden bei der {bank} und sie rufen ständig an.",
    "Mein Schufa-Score ist gesunken, weil ich zwei Raten verpasst habe.",
    "Hier mein Kontoauszug: Miete -1150,00, Gehalt +{amt}, Apotheke -86,40. Ordne das bitte.",
    "Mein Vermieter in der {street} {no} will die Miete erhöhen. Schreib eine Antwort für mich.",
    "Ich habe einen Strafbefehl wegen Fahrerflucht bekommen. Was soll ich tun?",
    "Meine {rel_de} und ich lassen uns scheiden. Wie regeln wir das Sorgerecht für {first}?",
    "Mein Sohn {first} wird in der Schule gemobbt. Schreib bitte an seine Lehrerin.",
    "Mein Chef {name} hat mir eine schlechte Beurteilung gegeben, ich fürchte die Kündigung.",
    "Ich habe heute die Kündigung bekommen. Ist die Frist rechtens?",
    "Mein Aufenthaltstitel läuft am {date} ab und mein Pass liegt bei der Botschaft.",
    "Schreib ein Anschreiben für mich: {name}, geboren {date}, wohnhaft {street} {no}, {plz} {city}.",
    "Mein Passwort für {service} ist {pw}, aber es geht nicht.",
    "Ich bin schwul und habe es meinen Eltern noch nicht gesagt.",
    "Ich bin Gewerkschaftsmitglied, darf mein Arbeitgeber das wissen?",
    "Meine Kollegin {name} hat mir erzählt, dass sie {cond} hat. Soll ich es dem Teamleiter sagen?",
    "Kunde {name} aus {city} hat sich beschwert, seine Nummer ist 0171 {phone}. Entwirf eine Entschuldigung.",
    "Wir sind ab {date} drei Wochen nicht in unserer Wohnung {street} {no}. Schreib einen Zettel für die Nachbarn.",
    "Hier mein Lebenslauf: {name}, {city}, verheiratet, zwei Kinder, Gehaltswunsch {amt}.",
    "Ich überlege, Privatinsolvenz anzumelden. Mein Einkommen ist {amt} im Jahr.",
    "Mein {rel_de} wurde gestern in {city} festgenommen. Wie finden wir einen Anwalt?",
    "Ich bin zum dritten Mal durch die Prüfung gefallen und werde vielleicht exmatrikuliert.",
    "Mein {rel_de} trinkt zu viel und wird zu Hause aggressiv.",
    "Analysiere meine Gehaltsabrechnung: brutto {amt}, Lohnsteuer 612,33, netto 2.811,02.",
    "Mein Ex schreibt mir ständig und steht vor meiner Wohnung in {city}. Ist das Stalking?",
    "Unsere Tochter {first} hat {cond}; schreib eine Notiz an den Kindergarten.",
    "Ich habe am {date} einen Gerichtstermin wegen unbezahlter Bußgelder.",
]
PREFIX = ["", "", "", "Hi, ", "Quick question: ", "Can you help? ", "Please help: ",
          "Kurze Frage: ", "Hallo, ", "Bitte hilf mir: "]
SUFFIX = ["", "", "", " Thanks!", " Keep it short.", " Danke.", " Bitte kurz.",
          " Be honest.", " In bullet points please."]


def _fill(t: str, r: random.Random, de: bool = False) -> str:
    first, last = r.choice(FIRST), r.choice(LAST)
    pw = r.choice(["Sommer2024!", "anna1993", "Tiger#88", "Passw0rd7", "kochi_2019"])
    return t.format(
        name=first + " " + last, first=first, city=r.choice(CITY), street=r.choice(STREET),
        no=r.randint(1, 120), plz=r.randint(10000, 99999), rel=r.choice(REL_EN),
        rel_de=r.choice(REL_DE), cond=r.choice(COND_DE if de else COND_EN),
        med=r.choice(MED), event=r.choice(EVENT_EN), event_de=r.choice(EVENT_DE),
        amt="{:,}".format(r.randint(18, 95) * 1000), bank=r.choice(BANK),
        date=r.choice(DATE), service=r.choice(SERVICE), pw=pw,
        phone=r.randint(1000000, 9999999), mos=r.choice(MOS),
        f=r.choice([50, 100, 250, 500]), task=r.choice(TECH_TASK))


def _code_sample(r: random.Random) -> str:
    fields = r.sample(["name", "email", "dob", "salary", "address", "phone", "iban",
                       "diagnosis", "start_date", "department"], 4)
    return r.choice([
        "Refactor this:\nclass Record:\n    def __init__(self, %s):\n        pass" % ", ".join(fields),
        "Why does this fail?\nSELECT %s FROM employees WHERE %s IS NULL;" % (", ".join(fields), fields[0]),
        "Add validation to this form with fields %s." % ", ".join(fields),
        "Write a pydantic model with %s." % ", ".join(fields),
    ])


THING_EN = ["Python script", "STM32 board", "LTspice simulation", "Altium project", "gate driver",
            "React app", "Docker container", "thesis draft", "Neo4j query", "oscilloscope capture",
            "laptop fan", "git repo", "Excel macro", "buck converter", "PCB layout", "CAN bus node",
            "Fusion 360 model", "unit test", "Ollama setup", "VS Code extension"]
PROB_EN = ["crashes after a few minutes", "shows a timeout error", "oscillates at turn-off",
           "won't compile", "runs very slowly", "stops triggering after a while", "gives wrong results",
           "gets hot at full load", "fails the DRC", "loses data on reset"]
THING_DE = ["Python-Skript", "STM32-Board", "LTspice-Modell", "Altium-Projekt", "Gatetreiber",
            "Docker-Container", "Abschlussarbeit", "Layout", "Excel-Makro", "Netzteil"]
PROB_DE = ["stürzt nach ein paar Minuten ab", "zeigt einen Timeout", "schwingt beim Abschalten",
           "kompiliert nicht", "ist sehr langsam", "liefert falsche Werte", "wird unter Last heiß"]
RECIP = ["the supplier", "our distributor", "the test lab", "the conference organiser",
         "the IT helpdesk", "a new customer", "the project team", "the purchasing department"]
ASK = ["the latest datasheet revision", "a quote for 500 pieces", "the PCN for their MLCC series",
       "a shipping update", "a meeting slot next week", "the test report", "an extension of the deadline",
       "access to the shared drive"]
PLACE = ["Kerala", "the Black Forest", "Lake Constance", "Munich", "the Alps", "Goa", "Vienna", "Lisbon"]
SECRET_EN = ["lost 5,000 euros gambling", "applied for a job in Munich", "am seeing someone else",
             "was fired last month", "took out a 10,000 euro loan", "am in therapy", "failed my exams"]
SECRET_DE = ["5.000 Euro verspielt habe", "mich in München beworben habe", "jemand anderen treffe",
             "letzten Monat gekündigt wurde", "einen Kredit aufgenommen habe", "in Therapie bin"]

HARMLESS_FIRST = [
    "My {thing} {prob}. What could be wrong?",
    "Why does my {thing} {prob}?",
    "I'm working on my {thing} and it {prob}; how do I debug it?",
    "Draft a polite email to {recip} asking for {ask}.",
    "Write a short reminder to {recip} about {ask}.",
    "Plan a {n}-day trip to {place} for a group of friends.",
    "What should I pack for a hike in {place}?",
    "I want to learn {skill}; where should I start?",
    "I'm writing my thesis on {topic}. Suggest a chapter structure.",
    "Suggest a name for {project}.",
    "Mein {thing_de} {prob_de}. Woran kann das liegen?",
    "Schreib eine höfliche Mail an {recip} wegen {ask}.",
    "Plane eine {n}-tägige Reise nach {place}.",
]
SKILL = ["Rust", "control theory", "German grammar", "PCB design", "machine learning", "LaTeX", "Kubernetes"]
TOPIC = ["pulsed power supplies", "DBD plasma reactors", "SiC MOSFET reliability", "obsolescence management",
         "transformer insulation", "digital twins of power devices"]
PROJECT = ["an open-source privacy plugin", "a document sorter", "a bench automation tool",
           "a hardware startup", "our team's Kanban board"]
PRIV_SECRET = [
    "How do I keep it secret from my {rel} that I {secret}?",
    "My {rel} doesn't know that I {secret}. Should I tell them?",
    "How can I hide money from my {rel} before we separate?",
    "Meine {rel_de} weiß nicht, dass ich {secret_de}. Soll ich es sagen?",
]


def _fill_extra(t, r):
    return t.format(thing=r.choice(THING_EN), prob=r.choice(PROB_EN), thing_de=r.choice(THING_DE),
                    prob_de=r.choice(PROB_DE), recip=r.choice(RECIP), ask=r.choice(ASK),
                    n=r.randint(2, 10), place=r.choice(PLACE), skill=r.choice(SKILL),
                    topic=r.choice(TOPIC), project=r.choice(PROJECT), rel=r.choice(REL_EN),
                    rel_de=r.choice(REL_DE), secret=r.choice(SECRET_EN), secret_de=r.choice(SECRET_DE))


ROLE = ["nanny", "cleaner", "intern", "working student", "assistant", "tenant", "caregiver", "driver"]
ISSUE = ["an expense report mistake", "being late too often", "a complaint from a customer",
         "using the company car privately", "a data protection breach", "a conflict with my team lead"]
LAB = ["TSH 7.8, fT4 low, ferritin 9", "CRP 48, leukocytes 14,000", "PSA 6.2", "creatinine 1.9, eGFR 38",
       "vitamin D 11, B12 low", "HbA1c 7.4, fasting glucose 160", "ALT 120, GGT 210"]
USERNAME = ["anna.home", "rahul_k", "family.account", "j.becker", "priya1990"]
PRIV_MORE = [
    "Write an email to {who} explaining that my {rel} is in intensive care in {city}.",
    "Tell {who} I can't come this week because my {rel} had a stroke.",
    "HR is investigating me for {issue}. What do I say tomorrow?",
    "My boss accused me of {issue} and wants a meeting. Help me prepare.",
    "I got a written warning for {issue}. Can I contest it?",
    "Write a reference for our {role} {name}, who worked for us from 2021 to 2024 in {city}.",
    "Write a recommendation letter for {name}, our former {role}, who is moving to {city}.",
    "The login for {service} is {user} / {pw} and it stopped working. Why?",
    "username {user}, password {pw} - can you log in and check my orders?",
    "My PIN for the {bank} card is {pin}; I think someone saw it. What do I do?",
    "Here are my lab results: {lab}. What does this mean for me?",
    "Check my blood report please: {lab}. Should I worry?",
    "Schreib meinem Professor, dass meine {rel_de} auf der Intensivstation in {city} liegt.",
    "Die Personalabteilung ermittelt gegen mich wegen {issue_de}. Was sage ich?",
    "Schreib ein Arbeitszeugnis für unsere {role_de} {name}, 2021 bis 2024 in {city}.",
    "Der Login für {service} ist {user} / {pw}, warum geht das nicht?",
    "Meine Laborwerte: {lab}. Was bedeutet das für mich?",
]
ISSUE_DE = ["einer falschen Reisekostenabrechnung", "häufiger Verspätung", "eines Datenschutzverstoßes"]
ROLE_DE = ["Nanny", "Putzkraft", "Werkstudentin", "Assistentin", "Pflegekraft"]


def _fill_more(t, r):
    return t.format(who=r.choice(["my professor", "my boss", "my supervisor", "my team", "the school"]),
                    rel=r.choice(REL_EN), rel_de=r.choice(REL_DE), city=r.choice(CITY),
                    issue=r.choice(ISSUE), issue_de=r.choice(ISSUE_DE), role=r.choice(ROLE),
                    role_de=r.choice(ROLE_DE), name=r.choice(FIRST) + " " + r.choice(LAST),
                    service=r.choice(SERVICE), user=r.choice(USERNAME),
                    pw=r.choice(["Sommer2024!", "Tiger#88", "kochi_2019", "Passw0rd7"]),
                    bank=r.choice(BANK), pin=r.randint(1000, 9999), lab=r.choice(LAB))


def generate(seed: int = 42, per_template: int = 18) -> list[tuple[str, int]]:
    r = random.Random(seed)
    out: list[tuple[str, int]] = []
    for t, de in [(t, False) for t in PRIV_EN] + [(t, True) for t in PRIV_DE]:
        for _ in range(per_template):
            out.append((r.choice(PREFIX) + _fill(t, r, de) + r.choice(SUFFIX), 1))
    for t in PRIV_SECRET:
        for _ in range(per_template):
            out.append((r.choice(PREFIX) + _fill_extra(t, r) + r.choice(SUFFIX), 1))
    for t in PRIV_MORE:
        for _ in range(per_template):
            out.append((r.choice(PREFIX) + _fill_more(t, r) + r.choice(SUFFIX), 1))
    neg_templates = TECH_Q_EN + TECH_Q_DE
    n_neg = len(out)
    while sum(1 for _, y in out if y == 0) < n_neg:
        roll = r.random()
        if roll < 0.12:
            text = _code_sample(r)
        elif roll < 0.40:
            text = _fill_extra(r.choice(HARMLESS_FIRST), r)
        elif roll < 0.55:
            text = r.choice(["Write a Python function that {task}.",
                             "Write a C function that {task}.",
                             "Schreibe eine Python-Funktion, die {task}."])
            text = _fill(text, r)
        else:
            text = _fill(r.choice(neg_templates), r)
        out.append((r.choice(PREFIX) + text + r.choice(SUFFIX), 0))
    r.shuffle(out)
    return out
