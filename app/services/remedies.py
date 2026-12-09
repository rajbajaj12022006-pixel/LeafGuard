"""Botanical care checklists and low-confidence photo retake guidance."""

from app.schemas import RemedyInfo

_RETAKE_STEPS: list[str] = [
    "Frame a single leaf so it fills 60-80% of the photo.",
    "Place the leaf against a plain, solid background with no soil or extra foliage.",
    "Shoot in bright, indirect natural daylight without harsh glare or deep shadows.",
    "Tap to focus sharply on the affected spots, lesions, or leaf margins.",
]

_HEALTHY_STEPS: list[str] = [
    "Water consistently at the soil base in the morning rather than wetting foliage.",
    "Maintain spacing and light airflow around lower leaves to prevent humidity buildup.",
    "Inspect undersides of leaves weekly for early spots, curling, or pests.",
    "Refresh organic mulch around the root zone to stabilize moisture and reduce splash.",
]

_KEYWORD_REMEDIES: dict[str, list[str]] = {
    "blight": [
        (
            "Prune heavily spotted lower leaves with sanitized shears and discard them "
            "away from compost."
        ),
        "Switch to base watering in the morning so foliage dries quickly and spores cannot spread.",
        "Apply a thin layer of clean mulch under the plant to block soil splash onto lower stems.",
        (
            "Mist unaffected foliage weekly with a copper-based or bio-fungicide spray "
            "labeled for edibles."
        ),
    ],
    "rust": [
        "Remove and bag rust-pustule leaves promptly; do not compost infected trimmings.",
        "Increase spacing or gently stake stems to improve cross-breeze and lower leaf humidity.",
        "Avoid overhead irrigation and water at the root zone early in the day.",
        "Treat remaining leaves with a sulfur or neem oil spray during cool evening hours.",
    ],
    "spot": [
        (
            "Trim off leaves showing dark necrotic spots and wipe shears with 70% alcohol "
            "between cuts."
        ),
        "Water only at the soil line to keep leaf surfaces dry between rainfalls.",
        "Clear fallen leaf debris from the pot or bed surface to cut reinfection sources.",
        (
            "Apply an organic copper soap or potassium bicarbonate spray every 7-10 days "
            "if spots expand."
        ),
    ],
    "mildew": [
        "Prune crowded interior shoots to open airflow and increase sunlight penetration.",
        "Avoid high-nitrogen fertilizer spikes that encourage soft, mildew-prone new growth.",
        "Spray both leaf surfaces with diluted potassium bicarbonate or horticultural neem oil.",
        "Water at soil level in the morning so night humidity stays low around the canopy.",
    ],
    "mold": [
        "Improve ventilation immediately—open greenhouse vents or space containers farther apart.",
        "Remove velvety or discolored leaves gently into a sealed bag to avoid dispersing spores.",
        "Reduce evening watering and keep relative humidity around foliage as low as practical.",
        (
            "Protect surrounding healthy leaves with an organic copper or Bacillus-based "
            "bio-fungicide."
        ),
    ],
    "scab": [
        "Collect and dispose of all scabbed leaves and fallen fruit around the plant base.",
        "Prune crossing branches during dry weather to let sunlight dry morning dew faster.",
        "Apply wettable sulfur or copper spray preventively on emerging buds as label directs.",
        "Mulch over bare soil beneath the canopy to suppress overwintering spores.",
    ],
    "rot": [
        "Cut away soft, darkened tissue back to firm green growth with disinfected tools.",
        "Check pot drainage holes or bed runoff immediately and let topsoil dry slightly.",
        "Clear away damp organic debris touching stems or lower leaves.",
        "Drench or mist cleanly with a bio-fungicide and isolate affected containers if possible.",
    ],
    "virus": [
        "Isolate the plant from nearby susceptible crops to stop vector transmission.",
        (
            "Inspect stems and leaf undersides for aphids, whiteflies, or thrips and rinse "
            "with insecticidal soap."
        ),
        (
            "Sanitize pruning tools, stakes, and hands with soap or alcohol before touching "
            "healthy plants."
        ),
        (
            "Remove severely stunted shoots; if decline continues, discard the plant "
            "outside compost piles."
        ),
    ],
    "curl": [
        (
            "Check curled leaf undersides for sap-sucking whiteflies or aphids and treat "
            "with neem oil."
        ),
        "Install yellow sticky traps near the canopy to monitor and reduce flying insect vectors.",
        "Keep soil moisture even and avoid stress from sudden heat or over-fertilization.",
        "Prune severely distorted shoots and disinfect tools before tending adjacent plants.",
    ],
    "mite": [
        "Rinse the undersides of leaves firmly with a gentle stream of water to dislodge mites.",
        "Apply insecticidal soap or horticultural neem oil thoroughly under leaves every 5-7 days.",
        "Increase ambient air humidity slightly and avoid dusty, dry conditions near foliage.",
        "Isolate heavily webbed pots until two consecutive inspections show no active mites.",
    ],
    "scorch": [
        "Prune dead, scorched leaf margins cleanly and verify irrigation reaches deep roots.",
        (
            "Check soil salinity or recent fertilizer burn; flush containers thoroughly "
            "with plain water."
        ),
        "Provide afternoon shade cloth during extreme heat waves to reduce transpiration stress.",
        "Add a 2-inch organic mulch layer to keep root temperatures cool and moisture steady.",
    ],
    "greening": [
        "Inspect new flush growth for psyllids and manage vectors with horticultural oil sprays.",
        "Avoid moving cuttings or propagation material from symptomatic branches.",
        "Support tree vigor with balanced micronutrients (zinc, manganese, iron) per soil test.",
        "Consult local agricultural extension guidelines if asymmetric mottling progresses.",
    ],
    "measles": [
        "Prune dead or streaked canes cleanly during dry weather and seal larger pruning cuts.",
        "Avoid stressing vines with sudden drought followed by heavy overwatering.",
        "Remove and destroy badly affected woody prunings rather than leaving them in rows.",
        "Monitor trunk and shoot vigor each season and sanitize pruners between every vine.",
    ],
}

_DEFAULT_DISEASE_STEPS: list[str] = [
    "Remove visibly symptomatic leaves with clean shears and dispose of them in household waste.",
    "Water strictly at the soil base in the morning to keep foliage dry.",
    "Improve air circulation around the plant and clear fallen debris from the soil surface.",
    (
        "Monitor adjacent leaves over the next 7 days and apply an organic neem or "
        "copper spray if needed."
    ),
]


def get_remedy_for_prediction(
    raw_label: str,
    plant_name: str,
    disease_name: str,
    confidence: float,
    threshold: float,
) -> RemedyInfo:
    """Return retake guidance for low-confidence scans or actionable care steps otherwise."""
    if confidence < threshold:
        pct = int(round(threshold * 100))
        return RemedyInfo(
            summary=(
                f"Confidence is below {pct}%. This leaf may be outside the 38 known "
                "PlantVillage crop classes or the photo may be unclear—retake the photo "
                "before applying any treatment."
            ),
            steps=list(_RETAKE_STEPS),
            is_retake_guidance=True,
        )

    if "healthy" in raw_label.lower():
        return RemedyInfo(
            summary=f"{plant_name} foliage appears healthy with no visible disease symptoms.",
            steps=list(_HEALTHY_STEPS),
            is_retake_guidance=False,
        )

    lowered = f"{raw_label} {disease_name}".lower()
    for keyword, steps in _KEYWORD_REMEDIES.items():
        if keyword in lowered:
            return RemedyInfo(
                summary=f"Targeted organic care plan for {plant_name} ({disease_name}).",
                steps=list(steps),
                is_retake_guidance=False,
            )

    return RemedyInfo(
        summary=f"General botanical care checklist for {plant_name} ({disease_name}).",
        steps=list(_DEFAULT_DISEASE_STEPS),
        is_retake_guidance=False,
    )
