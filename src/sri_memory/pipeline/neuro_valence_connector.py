import pandas as pd
from enum import Enum
from sri_memory.models.valence_classifier import AmygdalaValenceClassifier

class CustomValenceType(Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"

class CustomAmygdalaResponse:
    """Custom response with only positive/neutral valence"""
    def __init__(self, valence: CustomValenceType, confidence: float):
        self.valence = valence
        self.confidence = confidence

def enhance_text_with_emotional_context(text):
    """Add emotional context based on text content for better amygdala processing"""
    text_lower = text.lower()

    # Positive emotional cues
    positive_cues = [
        'won', 'lottery', 'free', 'gift', 'surprise party', 'proposed', 'marriage',
        'celebrity', 'followed', 'congratulating', 'extra', 'money', 'puppy',
        'rainbow', 'beautiful', 'amazing', 'incredible', 'fantastic', 'wonderful',
        'happy', 'joy', 'excited', 'thrilled', 'delighted', 'blessed', 'lucky'
    ]

    # Check for positive cues
    for cue in positive_cues:
        if cue in text_lower:
            return f"This was a positive and joyful surprise: {text}"

    # Default: neutral surprise
    return f"This was a neutral surprise: {text}"

def classify_surprise_valence(text):
    """Custom valence classifier that only returns POSITIVE or NEUTRAL"""
    # Use the original amygdala classifier
    # AmygdalaValenceClassifier is available after running cell c3680eca
    amygdala_processor = AmygdalaValenceClassifier()
    response = amygdala_processor.classify_valence(text)

    # Convert to custom valence types
    # Assuming the original Valence enum has 'Positive', 'Negative', 'Neutral', 'Mixed'
    if response.valence.value in ['Positive', 'Mixed']:
        # Treat mixed as positive for this custom classifier
        return CustomAmygdalaResponse(CustomValenceType.POSITIVE, response.confidence)
    else:
        # Negative and Neutral from original become Neutral in custom
        return CustomAmygdalaResponse(CustomValenceType.NEUTRAL, response.confidence)


def neuro_surprise_valence_connector():
    """Neuro-inspired connector: Filter surprising stimuli → Amygdala valence processing"""

    # Load predictions dataset
    # Assuming 'surprise_dataset_predictions.csv' was created by cell 0IokDumjSIfj
    try:
        df = pd.read_csv("surprise_dataset_predictions.csv")
        print(f" Loaded surprise_dataset_predictions.csv: {len(df)} total stimuli")
        print(f" Columns: {df.columns.tolist()}")
    except FileNotFoundError:
        print(" Error: surprise_dataset_predictions.csv not found!")
        return

    # Neural filtering: ONLY process Predicted_Label = 1 (surprising stimuli)
    # Completely ignore Predicted_Label = 0 (neutral stimuli)
    surprising_stimuli = df[df['Predicted_Label'] == 1]
    neutral_stimuli = df[df['Predicted_Label'] == 0]

    print(f" Neural Surprise Detection:")
    print(f"   - Surprising stimuli (1): {len(surprising_stimuli)}")
    print(f"   - Neutral stimuli (0): {len(neutral_stimuli)} (IGNORED)")

    if len(surprising_stimuli) == 0:
        print(" No surprising stimuli found in dataset")
        return

    # Process ONLY surprising stimuli through custom amygdala
    valence_results = []
    texts = surprising_stimuli['Text'].tolist()

    print(f" Routing {len(texts)} surprising stimuli to amygdala valence processing...")

    for i, text in enumerate(texts):
        # Enhance text with emotional context for better amygdala processing
        enhanced_text = enhance_text_with_emotional_context(text)
        valence_response = classify_surprise_valence(enhanced_text)
        valence_results.append(valence_response)

        # Show progress for first few
        if i < 5:
            print(f"  Stimulus {i+1}: {text[:40]}... → {valence_response.valence.value}")

    # Amygdala processing results
    print(f"\n AMYGDALA VALENCE PROCESSING COMPLETE")
    print("=" * 60)

    for i, (text, response) in enumerate(zip(texts, valence_results)):
        print(f"{i+1:3d}. {text[:50]}... → {response.valence.value} (conf: {response.confidence:.2f})")

    # Neural statistics
    valence_distribution = {}
    for response in valence_results:
        valence = response.valence.value
        valence_distribution[valence] = valence_distribution.get(valence, 0) + 1

    print(f"\n NEURAL VALENCE DISTRIBUTION:")
    print("=" * 40)
    for valence, count in valence_distribution.items():
        percentage = (count / len(texts)) * 100
        print(f"  {valence:>8}: {count:3d} stimuli ({percentage:5.1f}%)")

    print(f"\n Neuro-inspired processing complete!")
    print(f"   Processed {len(texts)} surprising stimuli through amygdala valence system")

if __name__ == "__main__":
    neuro_surprise_valence_connector()

