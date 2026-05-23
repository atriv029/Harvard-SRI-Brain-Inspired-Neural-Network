import enum

class Valence(enum.Enum):
    POSITIVE = "Positive"
    NEGATIVE = "Negative"
    NEUTRAL = "Neutral"
    MIXED = "Mixed" # For complex/ambiguous cases

class ValenceResponse:
    def __init__(self, valence: Valence, confidence: float, explanation: str = ""):
        self.valence = valence
        self.confidence = confidence
        self.explanation = explanation

    def __repr__(self):
        return f"ValenceResponse(valence={self.valence.value}, confidence={self.confidence:.2f}, explanation='{self.explanation[:50]}...')"

class AmygdalaValenceClassifier:
    """
    Simulates a simplified amygdala-like valence classification.
    Focuses on identifying positive, negative, or neutral emotional tone,
    especially in response to potentially surprising inputs.
    """

    def __init__(self, sensitivity: float = 0.7):
        """
        Initializes the classifier.

        Args:
            sensitivity: How sensitive the classifier is to strong emotional cues (0.0 to 1.0).
        """
        self.sensitivity = max(0.0, min(1.0, sensitivity)) # Ensure sensitivity is between 0 and 1

    def classify_valence(self, text: str) -> ValenceResponse:
        """
        Classifies the valence (positive, negative, neutral, mixed) of a given text.

        Args:
            text: The input text string. Can be plain text or potentially include
                  markers like "SURPRISE:" or "NEUTRAL:".

        Returns:
            A ValenceResponse object containing the predicted valence,
            a confidence score, and a brief explanation.
        """
        text_lower = text.lower()
        valence_scores = {
            Valence.POSITIVE: 0,
            Valence.NEGATIVE: 0,
            Valence.NEUTRAL: 0,
            Valence.MIXED: 0
        }
        explanation_parts = []

        # --- Keyword Analysis (Simplified) ---
        positive_keywords = ["happy", "joy", "love", "great", "amazing", "wonderful", "good", "excellent", "positive", "excited", "pleased", "fantastic", "awesome", "beautiful", "win", "lucky", "bonus", "gift"]
        negative_keywords = ["sad", "anger", "fear", "bad", "terrible", "awful", "negative", "stress", "worry", "anxious", "pain", "loss", "fail", "difficult", "problem", "worse", "shocked", "stunned", "horrible", "disaster"]
        neutral_keywords = ["the", "is", "are", "was", "were", "have", "has", "had", "go", "get", "do", "make", "say", "know", "think", "take", "see", "come", "want", "look", "use", "find", "give", "tell", "work", "call", "try", "ask", "need", "feel", "become", "leave", "put", "mean", "keep", "let", "begin", "seem", "help", "talk", "turn", "start", "show", "hear", "play", "run", "move", "live", "believe", "bring", "happen", "write", "provide", "sit", "stand", "lose", "pay", "meet", "include", "continue", "set", "learn", "change", "lead", "understand", "watch", "follow", "stop", "create", "speak", "read", "allow", "add", "spend", "grow", "open", "walk", "win", "offer", "remember", "consider", "buy", "serve", "die", "send", "build", "stay", "fall", "cut", "achieve", "draw", "design", "eat", "drink", "sleep", "walk", "run", "sit", "stand"] # Common words often neutral

        for keyword in positive_keywords:
            if keyword in text_lower:
                valence_scores[Valence.POSITIVE] += 1
                explanation_parts.append(f"contains positive keyword '{keyword}'")
        for keyword in negative_keywords:
            if keyword in text_lower:
                valence_scores[Valence.NEGATIVE] += 1
                explanation_parts.append(f"contains negative keyword '{keyword}'")
        for keyword in neutral_keywords:
             if keyword in text_lower:
                 valence_scores[Valence.NEUTRAL] += 0.1 # Small neutral score for common words

        # --- Simple Sentiment ---
        if "!" in text and valence_scores[Valence.POSITIVE] > valence_scores[Valence.NEGATIVE]:
             valence_scores[Valence.POSITIVE] += 0.5 # Exclamation can amplify positive
             explanation_parts.append("contains '!' amplifying positive tone")
        elif "!" in text and valence_scores[Valence.NEGATIVE] > valence_scores[Valence.POSITIVE]:
             valence_scores[Valence.NEGATIVE] += 0.5 # Exclamation can amplify negative
             explanation_parts.append("contains '!' amplifying negative tone")
        elif "?" in text:
            valence_scores[Valence.NEUTRAL] += 0.3 # Questions can lean neutral/uncertain
            explanation_parts.append("contains '?' suggesting neutrality/uncertainty")


        # --- Consider Surprise Marker (if present) ---
        is_surprise = "surprise:" in text_lower
        is_neutral_marker = "neutral:" in text_lower

        if is_surprise:
            # Surprise can be positive or negative depending on context
            # If positive keywords are present, lean positive surprise
            if valence_scores[Valence.POSITIVE] > valence_scores[Valence.NEGATIVE]:
                valence_scores[Valence.POSITIVE] += 1.0 * self.sensitivity # Amplify positive if sensitive
                explanation_parts.append("is marked SURPRISE and leans positive")
            # If negative keywords are present, lean negative surprise
            elif valence_scores[Valence.NEGATIVE] > valence_scores[Valence.POSITIVE]:
                 valence_scores[Valence.NEGATIVE] += 1.0 * self.sensitivity # Amplify negative if sensitive
                 explanation_parts.append("is marked SURPRISE and leans negative")
            else:
                # Ambiguous surprise - could be mixed or neutral surprise
                valence_scores[Valence.MIXED] += 1.0 * self.sensitivity # Sensitive to mixed/neutral surprise
                explanation_parts.append("is marked SURPRISE but valence is ambiguous")
        elif is_neutral_marker:
             valence_scores[Valence.NEUTRAL] += 1.0 # Strong neutral indicator
             explanation_parts.append("is marked NEUTRAL")


        # --- Determine Final Valence ---
        total_score = sum(valence_scores.values())
        if total_score == 0:
             # Default to neutral if no cues found
             predicted_valence = Valence.NEUTRAL
             confidence = 0.5 # Low confidence
             explanation_parts.append("no strong valence cues found")
        else:
            # Find valence with the highest score
            max_valence = max(valence_scores, key=valence_scores.get)
            predicted_valence = max_valence

            confidence = valence_scores[predicted_valence] / total_score

            # Adjust confidence based on sensitivity - more sensitive means higher confidence in detected emotion
            confidence = confidence * self.sensitivity + (1 - self.sensitivity) * 0.5 # Blend with baseline 0.5

            sorted_valences = sorted(valence_scores, key=valence_scores.get, reverse=True)
            if len(sorted_valences) > 1:
                score1 = valence_scores[sorted_valences[0]]
                score2 = valence_scores[sorted_valences[1]]
                if score1 > 0 and score2 > 0 and (score1 - score2) / score1 < 0.3 and (is_surprise or valence_scores[Valence.MIXED] > 0): # Threshold 0.3 difference for mixed
                    predicted_valence = Valence.MIXED
                    confidence = max(0.3, confidence * 0.8) # Lower confidence for mixed
                    explanation_parts.append("scores for multiple valences are close")


        # --- Final Explanation ---
        explanation = "Based on keywords and markers: " + ", ".join(explanation_parts) if explanation_parts else "No specific valence cues detected."
        if len(explanation) > 200: explanation = explanation[:200] + "..."


        return ValenceResponse(predicted_valence, confidence, explanation)

if __name__ == "__main__":
    classifier = AmygdalaValenceClassifier(sensitivity=0.8)

    test_texts = [
        "I am so happy today!",                     # Positive
        "This is a terrible situation.",            # Negative
        "The sky is blue.",                         # Neutral
        "SURPRISE: I won the lottery!",             # Positive Surprise
        "SURPRISE: The building exploded!",         # Negative Surprise
        "NEUTRAL: Just a regular day.",             # Neutral
        "It's good but also a little scary.",       # Mixed (potentially)
        "Wow, that's unbelievable and amazing!",    # Positive Surprise (keywords)
        "Oh no, I can't believe this happened, it's awful.", # Negative Surprise (keywords)
        "SURPRISE: It's just a normal rock."        # Neutral Surprise (ambiguous)
    ]

    print("--- Amygdala Valence Classifier Test ---")
    for text in test_texts:
        response = classifier.classify_valence(text)
        print(f"Text: '{text}'")
        print(f"  -> Valence: {response.valence.value}, Confidence: {response.confidence:.2f}")
        print(f"  -> Explanation: {response.explanation}")
        print("-" * 20)

