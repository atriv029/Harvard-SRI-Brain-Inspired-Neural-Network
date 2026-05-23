import numpy as np
import torch
from scipy.stats import entropy

class BrainInspiredMetrics:
    def __init__(self, id2label=None, label2id=None): # Accept id2label and label2id
        self.id2label = id2label or {i: emotion for i, emotion in enumerate([
            'joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise', 'pride', 'guilt', 'confusion', 'calm'
        ])}
        self.label2id = label2id or {emotion: i for i, emotion in enumerate([
            'joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise', 'pride', 'guilt', 'confusion', 'calm'
        ])}

        self.emotion_arousal_map = {
            'joy': 0.8, 'sadness': 0.3, 'anger': 0.9, 'fear': 0.9,
            'disgust': 0.7, 'surprise': 0.8, 'pride': 0.6, 'guilt': 0.4,
            'confusion': 0.5, 'calm': 0.2
        }

        self.emotion_valence_map = {
            'joy': 0.9, 'sadness': -0.8, 'anger': -0.7, 'fear': -0.9,
            'disgust': -0.6, 'surprise': 0.3, 'pride': 0.8, 'guilt': -0.5,
            'confusion': -0.2, 'calm': 0.4
        }

    def compute_amygdala_response(self, probs, labels):
        """Simulate amygdala response based on emotional intensity"""
        arousal_scores = []
        valence_scores = []

        for i, (prob, label) in enumerate(zip(probs, labels)):
            # Calculate expected arousal and valence
            expected_arousal = sum(prob[j] * self.emotion_arousal_map.get(self.id2label[j], 0.5)
                                 for j in range(len(prob)))
            expected_valence = sum(prob[j] * self.emotion_valence_map.get(self.id2label[j], 0.0)
                                 for j in range(len(prob)))

            arousal_scores.append(expected_arousal)
            valence_scores.append(expected_valence)

        return np.array(arousal_scores), np.array(valence_scores)

    def compute_attention_entropy(self, attention_weights):
        if attention_weights is None:
            return None
        attention_entropy = entropy(attention_weights, axis=-1)
        return attention_entropy.mean(axis=1)

    def compute_confidence_calibration(self, probs, labels):
        """Measure how well-calibrated the model's confidence is"""
        confidence_levels = np.linspace(0.1, 1.0, 10)
        calibration_errors = []

        for conf_level in confidence_levels:
            high_conf_mask = probs.max(axis=1) >= conf_level
            if high_conf_mask.sum() > 0:
                high_conf_acc = (probs.argmax(axis=1)[high_conf_mask] == labels[high_conf_mask]).mean()
                calibration_error = abs(high_conf_acc - conf_level)
                calibration_errors.append(calibration_error)

        return np.mean(calibration_errors) if calibration_errors else 0.0

    def compute_emotional_ambiguity(self, probs):
        # Sort probabilities for each sample
        sorted_probs = np.sort(probs, axis=1)[:, ::-1]

        # Ambiguity is high when top-2 probabilities are close
        ambiguity_scores = 1 - (sorted_probs[:, 0] - sorted_probs[:, 1])
        return ambiguity_scores

    def compute_processing_speed(self, attention_weights):
        if attention_weights is None:
            return None

        # Faster processing when attention is more focused
        attention_focus = attention_weights.max(axis=-1).mean(axis=1)
        processing_speed = 1 / (1 + attention_focus)  # Inverse relationship
        return processing_speed

