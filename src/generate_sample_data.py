"""Step 1: Generate 150 realistic, messy skincare product reviews.

Includes:
- Hinglish reviews (mix of Hindi and English)
- Sarcastic reviews
- Spelling typos and informal text
- Blank / whitespace-only rows
- Exact and near-exact duplicate rows
- Possible skin reaction reports (for human escalation testing)
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path
import pandas as pd

from src.config import DATA_DIR, RAW_REVIEWS_PATH


PRODUCTS = [
    "GlowCare Vitamin C Serum",
    "DewDrop Hyaluronic Moisturizer",
    "SunShield SPF 50 Matte",
    "PureCalm Gentle Cleanser",
    "ClearFix Niacinamide 10%",
]

CUSTOMERS = [
    "Aarav S.", "Priya M.", "Neha K.", "Rohan V.", "Ananya D.",
    "Vikram P.", "Sneha R.", "Kabir T.", "Ishita G.", "Rahul B.",
    "Meera N.", "Arjun L.", "Pooja C.", "Siddharth J.", "Kavya A.",
]


def _build_review_pool() -> list[tuple[str, int, str]]:
    """Return a curated pool of (review_text, rating, product_name) tuples.

    Total count is carefully balanced to equal 150 rows once blanks and
    duplicates are included.
    """
    # 1. Hinglish reviews (25)
    hinglish = [
        ("Bahut mast sunscreen hai yaar, bilkul white cast nahi deta.", 5, "SunShield SPF 50 Matte"),
        ("Paisa barbaad hai, 3 weeks use kiya par koi glow nahi aaya.", 1, "GlowCare Vitamin C Serum"),
        ("Thik thak hai, matlab daily use ke liye chalega par price thoda zyada hai.", 3, "DewDrop Hyaluronic Moisturizer"),
        ("Bottle aadhi khali aayi aur cap bhi toota hua tha, ekdum bekar packaging.", 1, "GlowCare Vitamin C Serum"),
        ("Meri oily skin pe bilkul chipchipa nahi lagta, love it!", 5, "SunShield SPF 50 Matte"),
        ("Delivery bahut late hui, 10 din lag gaye aane mein.", 2, "PureCalm Gentle Cleanser"),
        ("Facewash toh accha hai par fragrance thodi strong hai mere liye.", 4, "PureCalm Gentle Cleanser"),
        ("Koi farak nahi pada spots pe, bakwas serum hai.", 1, "ClearFix Niacinamide 10%"),
        ("Mummy ko bhi pasand aaya, skin soft ho gayi hai ekdum.", 5, "DewDrop Hyaluronic Moisturizer"),
        ("Pump kaam hi nahi kar raha, naya bottle kholte hi atak gaya.", 2, "ClearFix Niacinamide 10%"),
        ("Sasta aur accha option hai, budget friendly cleanser.", 5, "PureCalm Gentle Cleanser"),
        ("Itna watery texture hai jaise paani mila diya ho.", 2, "GlowCare Vitamin C Serum"),
        ("Garmi mein best hai, paseena aane pe bhi melt nahi hota.", 5, "SunShield SPF 50 Matte"),
        ("Seal open tha jab parcel mila, duplicate product lag raha hai.", 1, "GlowCare Vitamin C Serum"),
        ("Pehle week mein thoda dry laga par ab skin set ho gayi hai.", 4, "ClearFix Niacinamide 10%"),
        ("Quantity bahut kam hai is rate ke hisaab se.", 2, "DewDrop Hyaluronic Moisturizer"),
        ("Subah lagane ke baad makeup smooth baith jata hai, super happy.", 5, "DewDrop Hyaluronic Moisturizer"),
        ("Smell ajeeb si aa rahi hai, shayad purana stock bhej diya.", 1, "GlowCare Vitamin C Serum"),
        ("Average product hai, hype ke layak toh bilkul nahi laga.", 3, "ClearFix Niacinamide 10%"),
        ("Mere bhai ne bhi order kiya, dono ko suit kar gaya.", 5, "PureCalm Gentle Cleanser"),
        ("Courier wale ne box phenk diya aur glass dropper toot gaya.", 1, "GlowCare Vitamin C Serum"),
        ("Thoda mehenga hai par results ache dikh rahe hain 2 hafte mein.", 4, "ClearFix Niacinamide 10%"),
        ("Bilkul moisturize nahi karta, 1 ghante mein skin fir dry ho jati hai.", 2, "DewDrop Hyaluronic Moisturizer"),
        ("Best budget SPF in India, dubara pakka mangwaungi.", 5, "SunShield SPF 50 Matte"),
        ("Customer support reply hi nahi karta, order missing item hai.", 1, "PureCalm Gentle Cleanser"),
    ]

    # 2. Sarcastic reviews (15)
    sarcasm = [
        ("Amazing product if you enjoy smelling like burnt oranges all day.", 1, "GlowCare Vitamin C Serum"),
        ("10/10 for turning my face into a sticky frying pan in 5 minutes.", 1, "SunShield SPF 50 Matte"),
        ("Oh wonderful, half the serum leaked into the bubble wrap so my box smells great!", 1, "GlowCare Vitamin C Serum"),
        ("Love how this 'gentle' cleanser strips my skin drier than the Sahara desert.", 1, "PureCalm Gentle Cleanser"),
        ("Paying 999 for 15ml of mostly water is definitely my new favorite hobby.", 2, "ClearFix Niacinamide 10%"),
        ("Great job delivering my package 2 weeks after the wedding I bought it for.", 1, "DewDrop Hyaluronic Moisturizer"),
        ("Truly magical—it made my wallet lighter and changed nothing on my face.", 2, "GlowCare Vitamin C Serum"),
        ("Thank you for the free ghost effect! This 'no white cast' SPF made me look like Casper.", 1, "SunShield SPF 50 Matte"),
        ("So innovative! A moisturizer that somehow makes skin feel tighter.", 2, "DewDrop Hyaluronic Moisturizer"),
        ("My favorite part was playing puzzle with the shattered glass bottle.", 1, "ClearFix Niacinamide 10%"),
        ("Brilliant pump design that refuses to pump anything out.", 2, "PureCalm Gentle Cleanser"),
        ("Wow, arrived with a broken seal and suspiciously yellowish liquid. Feels super safe.", 1, "GlowCare Vitamin C Serum"),
        ("Nothing says luxury skincare like a half-filled jar with fingerprints on the lid.", 1, "DewDrop Hyaluronic Moisturizer"),
        ("Sure, if 'matte finish' means shiny enough to signal airplanes.", 2, "SunShield SPF 50 Matte"),
        ("Thanks for sending an empty cardboard box, the air inside was very refreshing.", 1, "ClearFix Niacinamide 10%"),
    ]

    # 3. Reviews with realistic typos (20)
    typos = [
        ("recieved the packge today and bottle was leking everywher.", 1, "GlowCare Vitamin C Serum"),
        ("amzing mosturizer!! my skn feels so soft and hyrated all day.", 5, "DewDrop Hyaluronic Moisturizer"),
        ("verry gud cleansr dosent dry out my face at all.", 5, "PureCalm Gentle Cleanser"),
        ("expencive for the small quantty, expected biger bottle.", 3, "ClearFix Niacinamide 10%"),
        ("sunscren leaves slight whte cast on medium skintone.", 3, "SunShield SPF 50 Matte"),
        ("delvery took 9 dayz, trackng link was not workng.", 2, "PureCalm Gentle Cleanser"),
        ("gud serm, dark spots fadding slowly aftr 3 wks.", 4, "GlowCare Vitamin C Serum"),
        ("the droppr is brokn and cant take out product proprly.", 2, "ClearFix Niacinamide 10%"),
        ("okish prodct, nthing special abt it tbh.", 3, "DewDrop Hyaluronic Moisturizer"),
        ("lovd the lightweght gel textre, absorbs super fast!", 5, "DewDrop Hyaluronic Moisturizer"),
        ("smels wierd like expired medcine, plese check batch.", 1, "GlowCare Vitamin C Serum"),
        ("no breakoutss and pores look littl smaller now.", 4, "ClearFix Niacinamide 10%"),
        ("cap was loose so half loton spilled in transit.", 1, "PureCalm Gentle Cleanser"),
        ("best spf i hav used till nw, zero greasines.", 5, "SunShield SPF 50 Matte"),
        ("overpricedd, local drugstore brand works bettr.", 2, "DewDrop Hyaluronic Moisturizer"),
        ("my sister recomended this and im glad i bout it.", 5, "PureCalm Gentle Cleanser"),
        ("textur is too thick and pils under foundaton.", 2, "SunShield SPF 50 Matte"),
        ("gud for senstive dry skin, no fragrance at all.", 5, "DewDrop Hyaluronic Moisturizer"),
        ("box was crused badly when courier handd it over.", 2, "ClearFix Niacinamide 10%"),
        ("didnt see much diffrence even after finishng full bottl.", 2, "GlowCare Vitamin C Serum"),
    ]

    # 4. Possible skin reaction reviews (14) - MUST trigger human review
    skin_reactions = [
        ("Used it twice and got red itchy rashes all over my cheeks.", 1, "GlowCare Vitamin C Serum"),
        ("Skin pe bahut jalan aur khujli ho rahi hai lagane ke baad.", 1, "ClearFix Niacinamide 10%"),
        ("Severe burning sensation around my eyes and nose within 10 minutes!", 1, "SunShield SPF 50 Matte"),
        ("Broke out into painful cystic pimples and redness after 3 days.", 1, "DewDrop Hyaluronic Moisturizer"),
        ("My face swelled up slightly and developed tiny hives overnight.", 1, "GlowCare Vitamin C Serum"),
        ("Chehre pe laal daane nikal aaye hain aur skin peel ho rahi hai.", 1, "ClearFix Niacinamide 10%"),
        ("Had an allergic reaction, had to consult a dermatologist.", 1, "PureCalm Gentle Cleanser"),
        ("Stings badly whenever I apply it and leaves red patches.", 1, "GlowCare Vitamin C Serum"),
        ("Caused intense itching and dryness around my mouth.", 1, "PureCalm Gentle Cleanser"),
        ("Got tiny blisters on my jawline after using this sunscreen.", 1, "SunShield SPF 50 Matte"),
        ("Wait—mere forehead pe irritation aur redness aa gayi hai isse.", 2, "ClearFix Niacinamide 10%"),
        ("Even a pea-sized drop gave me a burning rash on sensitive skin.", 1, "DewDrop Hyaluronic Moisturizer"),
        ("Started getting acne flare-ups and inflammation right after switching to this.", 1, "DewDrop Hyaluronic Moisturizer"),
        ("Mild tingling turned into painful redness and flaking skin.", 1, "GlowCare Vitamin C Serum"),
    ]

    # 5. Clean/standard positive, neutral, and complaint reviews (58)
    standard = [
        ("Gentle on my combination skin and removes sunscreen effortlessly.", 5, "PureCalm Gentle Cleanser"),
        ("Brightened my dull skin noticeably in four weeks. Will repurchase.", 5, "GlowCare Vitamin C Serum"),
        ("Zero white cast and feels breathable even in humid weather.", 5, "SunShield SPF 50 Matte"),
        ("Light hydration without clogging pores. Great under makeup.", 5, "DewDrop Hyaluronic Moisturizer"),
        ("Helped calm oiliness around my T-zone within two weeks.", 4, "ClearFix Niacinamide 10%"),
        ("Good daily cleanser, though I wish the bottle was larger.", 4, "PureCalm Gentle Cleanser"),
        ("Packaging was neat and tamper-proof. Arrived in 2 days.", 5, "SunShield SPF 50 Matte"),
        ("Serum oxidized slightly and turned dark orange before I finished it.", 2, "GlowCare Vitamin C Serum"),
        ("Moisturizer is decent for summer, not rich enough for winter.", 3, "DewDrop Hyaluronic Moisturizer"),
        ("Bottle arrived cracked at the bottom. Disappointed with courier handling.", 1, "GlowCare Vitamin C Serum"),
        ("No fragrance, non-foaming, very soothing after exfoliation.", 5, "PureCalm Gentle Cleanser"),
        ("Way too expensive for a basic 30ml niacinamide serum.", 2, "ClearFix Niacinamide 10%"),
        ("Pills terribly whenever layered over vitamin C.", 2, "SunShield SPF 50 Matte"),
        ("Delivered quickly and well wrapped in honeycomb paper.", 5, "DewDrop Hyaluronic Moisturizer"),
        ("Didn't see any glow or fading of post-acne marks after a month.", 2, "GlowCare Vitamin C Serum"),
        ("Neutral experience. Hydrates okay, nothing extraordinary.", 3, "DewDrop Hyaluronic Moisturizer"),
        ("Missing one item from my combo order, still waiting for support.", 1, "PureCalm Gentle Cleanser"),
        ("Love the matte finish! Finally a sunscreen my husband also uses.", 5, "SunShield SPF 50 Matte"),
        ("Dropper rubber tip tore after a week of normal use.", 2, "ClearFix Niacinamide 10%"),
        ("Feels refreshing and doesn't leave that tight squeaky feeling.", 5, "PureCalm Gentle Cleanser"),
        ("Bottle label was peeling off and looked dusty on arrival.", 2, "DewDrop Hyaluronic Moisturizer"),
        ("Super lightweight serum, absorbs in seconds with no stickiness.", 5, "ClearFix Niacinamide 10%"),
        ("Works well, just slightly pricey compared to similar formulas.", 4, "SunShield SPF 50 Matte"),
        ("Product was near expiry date—only 2 months left!", 1, "GlowCare Vitamin C Serum"),
        ("Consistent quality every time I reorder. Staple in my routine.", 5, "PureCalm Gentle Cleanser"),
        ("The pump dispenses way too much product at once.", 3, "DewDrop Hyaluronic Moisturizer"),
        ("Not waterproof at all, washes off with a little sweat.", 2, "SunShield SPF 50 Matte"),
        ("Helped smooth small texture bumps on my forehead.", 4, "ClearFix Niacinamide 10%"),
        ("Received wrong product—ordered Vitamin C, got Cleanser instead.", 1, "GlowCare Vitamin C Serum"),
        ("Hydrating enough for daytime under SPF.", 4, "DewDrop Hyaluronic Moisturizer"),
        ("Texture feels grainy like undissolved powder.", 2, "GlowCare Vitamin C Serum"),
        ("Soft lather and zero eye sting when washing near lashes.", 5, "PureCalm Gentle Cleanser"),
        ("It's okay for the discount price, wouldn't pay full MRP.", 3, "ClearFix Niacinamide 10%"),
        ("Outer carton was soggy from rain delivery, inner bottle survived.", 3, "SunShield SPF 50 Matte"),
        ("Noticeable radiance boost before my sister's wedding!", 5, "GlowCare Vitamin C Serum"),
        ("Leaves a weird silicone film that balls up if you rub your face.", 2, "SunShield SPF 50 Matte"),
        ("Very mild and calming, great morning face wash.", 5, "PureCalm Gentle Cleanser"),
        ("Took 12 days to deliver to Bengaluru with zero tracking updates.", 1, "DewDrop Hyaluronic Moisturizer"),
        ("Bottle leaked slightly around the neck during shipping.", 2, "ClearFix Niacinamide 10%"),
        ("Keeps my skin plump overnight in an AC room.", 5, "DewDrop Hyaluronic Moisturizer"),
        ("Zero noticeable change in dark spots after 6 weeks.", 2, "GlowCare Vitamin C Serum"),
        ("Decent sunscreen, slightly dewy rather than true matte.", 3, "SunShield SPF 50 Matte"),
        ("Cap doesn't click shut properly for travel.", 3, "PureCalm Gentle Cleanser"),
        ("My holy grail moisturizer—on my fourth tub now.", 5, "DewDrop Hyaluronic Moisturizer"),
        ("Serum turned cloudy after 10 days on my bathroom shelf.", 2, "GlowCare Vitamin C Serum"),
        ("Good value pack during the sale, works as advertised.", 4, "ClearFix Niacinamide 10%"),
        ("Too heavy for humid Mumbai weather.", 2, "DewDrop Hyaluronic Moisturizer"),
        ("Clean ingredient list and no artificial perfume.", 5, "PureCalm Gentle Cleanser"),
        ("Arrived next day in perfect condition!", 5, "SunShield SPF 50 Matte"),
        ("Doesn't lather much, which took getting used to, but works well.", 4, "PureCalm Gentle Cleanser"),
        ("Price went up by 200 rupees without any change in quantity.", 2, "ClearFix Niacinamide 10%"),
        ("Makes my skin look healthy and dewy without grease.", 5, "GlowCare Vitamin C Serum"),
        ("Pump stopped working halfway through the bottle.", 2, "DewDrop Hyaluronic Moisturizer"),
        ("No white cast on deep skin tone—tested outdoors all afternoon.", 5, "SunShield SPF 50 Matte"),
        ("Received a half-used looking tube without foil seal.", 1, "SunShield SPF 50 Matte"),
        ("Okay cleanser for normal skin, nothing groundbreaking.", 3, "PureCalm Gentle Cleanser"),
        ("Noticeably reduced excess shine by midday.", 4, "ClearFix Niacinamide 10%"),
        ("Vitamin C serum feels gentle and didn't oxidize in 2 months.", 5, "GlowCare Vitamin C Serum"),
    ]

    # 6. Blank / whitespace rows (8)
    blanks = [
        ("", 5, "GlowCare Vitamin C Serum"),
        ("   ", 4, "DewDrop Hyaluronic Moisturizer"),
        ("\n\t ", 3, "SunShield SPF 50 Matte"),
        ("", 1, "PureCalm Gentle Cleanser"),
        ("  ", 5, "ClearFix Niacinamide 10%"),
        ("", 2, "GlowCare Vitamin C Serum"),
        ("   \n ", 4, "SunShield SPF 50 Matte"),
        ("", 3, "DewDrop Hyaluronic Moisturizer"),
    ]

    # 7. Exact and near-exact duplicate rows (10)
    duplicates = [
        ("Bahut mast sunscreen hai yaar, bilkul white cast nahi deta.", 5, "SunShield SPF 50 Matte"),
        ("  Bahut mast sunscreen hai yaar, bilkul white cast nahi deta.  ", 5, "SunShield SPF 50 Matte"),
        ("Paisa barbaad hai, 3 weeks use kiya par koi glow nahi aaya.", 1, "GlowCare Vitamin C Serum"),
        ("Used it twice and got red itchy rashes all over my cheeks.", 1, "GlowCare Vitamin C Serum"),
        ("Gentle on my combination skin and removes sunscreen effortlessly.", 5, "PureCalm Gentle Cleanser"),
        ("recieved the packge today and bottle was leking everywher.", 1, "GlowCare Vitamin C Serum"),
        ("Zero white cast and feels breathable even in humid weather.", 5, "SunShield SPF 50 Matte"),
        ("Delivered quickly and well wrapped in honeycomb paper.", 5, "DewDrop Hyaluronic Moisturizer"),
        ("Bottle arrived cracked at the bottom. Disappointed with courier handling.", 1, "GlowCare Vitamin C Serum"),
        ("amzing mosturizer!! my skn feels so soft and hyrated all day.", 5, "DewDrop Hyaluronic Moisturizer"),
    ]

    all_reviews = hinglish + sarcasm + typos + skin_reactions + standard + blanks + duplicates
    assert len(all_reviews) == 150, f"Expected 150 reviews, got {len(all_reviews)}"
    return all_reviews


def generate_sample_reviews(output_path: Path = RAW_REVIEWS_PATH, seed: int = 42) -> pd.DataFrame:
    """Create 150 messy skincare reviews and save them to CSV."""
    rng = random.Random(seed)
    pool = _build_review_pool()
    rng.shuffle(pool)

    start_date = date(2026, 10, 1)
    rows = []
    for idx, (text, rating, product) in enumerate(pool, start=1):
        review_day = start_date + timedelta(days=rng.randint(0, 70))
        rows.append(
            {
                "review_id": f"REV-{idx:03d}",
                "customer_name": rng.choice(CUSTOMERS),
                "product_name": product,
                "rating": rating,
                "review_date": review_day.isoformat(),
                "review_text": text,
            }
        )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    generated_df = generate_sample_reviews()
    print(f"Generated {len(generated_df)} raw reviews at {RAW_REVIEWS_PATH}")
