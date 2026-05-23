from datasets import load_dataset

def load_goemotions_data():
    """Load GoEmotions dataset - real Reddit comments with emotion labels"""
    try:
        from datasets import load_dataset
        print("Loading GoEmotions dataset...")

        # Load the dataset
        dataset = load_dataset("go_emotions")

        surprise_texts = []
        neutral_texts = []

        # Get emotion names for reference
        emotion_names_list = dataset['train'].features['labels'].feature.names

        # Define surprise-related emotions (expanded list)
        surprise_related_emotions = [
            'surprise', 'amusement', 'excitement', 'joy', 'love', 'admiration',
            'desire', 'optimism', 'caring', 'pride', 'entertainment', 'relief',
            'realization', 'confusion', 'curiosity', 'interest', 'approval'
        ]

        # Define neutral/calm emotions
        neutral_emotions = [
            'neutral', 'approval', 'realization', 'relief', 'caring', 'pride',
            'admiration', 'optimism', 'confusion', 'curiosity', 'interest'
        ]

        # Go through each split (train, validation, test)
        for split in ['train', 'validation', 'test']:
            for item in dataset[split]:
                text = item['text'].strip()
                if len(text.split()) < 3:  # Skip very short texts
                    continue
                if len(text.split()) > 50:  # Skip very long texts
                    continue

                emotions = item['labels']
                emotion_names = [emotion_names_list[i] for i in emotions]

                # Check for surprise-related emotions
                has_surprise_emotion = any(emotion in surprise_related_emotions for emotion in emotion_names)

                # Check for neutral emotions or no emotions
                has_neutral_emotion = any(emotion in neutral_emotions for emotion in emotion_names) or len(emotions) == 0

                # Additional surprise indicators in text
                surprise_keywords = [
                    'wow', 'omg', 'holy', 'amazing', 'incredible', 'unbelievable',
                    'shocked', 'surprised', 'stunned', 'flabbergasted', 'astonished',
                    'mind blown', 'can\'t believe', 'never expected', 'out of nowhere',
                    'suddenly', 'unexpectedly', 'shocking', 'amazing', 'incredible',
                    'wow', 'omg', 'holy', 'crazy', 'insane', 'mind-blowing',
                    'jaw-dropping', 'eye-opening', 'game-changing', 'revolutionary',
                    'breakthrough', 'miracle', 'magical', 'fantastic', 'wonderful',
                    'extraordinary', 'phenomenal', 'spectacular', 'marvelous',
                    'stunning', 'breathtaking', 'awe-inspiring', 'remarkable'
                ]

                text_lower = text.lower()
                has_surprise_keywords = any(keyword in text_lower for keyword in surprise_keywords)

                # Classify as surprise if it has surprise emotions OR surprise keywords
                if has_surprise_emotion or has_surprise_keywords:
                    surprise_texts.append(text)
                # Classify as neutral if it has neutral emotions and no surprise indicators
                elif has_neutral_emotion and not has_surprise_keywords:
                    neutral_texts.append(text)

        # Remove duplicates while preserving order
        surprise_texts = list(dict.fromkeys(surprise_texts))
        neutral_texts = list(dict.fromkeys(neutral_texts))

        print(f"Found {len(surprise_texts)} surprise texts and {len(neutral_texts)} neutral texts from GoEmotions")
        print(f"Surprise texts include: {len([t for t in surprise_texts if any(kw in t.lower() for kw in ['wow', 'omg', 'amazing', 'incredible'])])} with explicit surprise keywords")
        return surprise_texts, neutral_texts

    except Exception as e:
        print(f"Could not load GoEmotions: {e}")
        return [], []


def load_additional_goemotions_data():
    """Load additional surprise-related data from other emotion categories"""
    try:
        from datasets import load_dataset
        print("Loading additional GoEmotions data from other emotion categories...")

        dataset = load_dataset("go_emotions")
        additional_surprise_texts = []

        # Get emotion names for reference
        emotion_names_list = dataset['train'].features['labels'].feature.names

        # Additional emotions that might contain surprising content
        additional_emotions = [
            'anger', 'disgust', 'fear', 'sadness', 'embarrassment', 'grief',
            'nervousness', 'remorse', 'disappointment', 'disapproval', 'annoyance',
            'disgust', 'fear', 'sadness', 'embarrassment', 'grief', 'nervousness',
            'remorse', 'disappointment', 'disapproval', 'annoyance', 'anger'
        ]

        # Surprise-indicating phrases that might appear in negative emotions
        surprise_phrases = [
            'can\'t believe', 'never thought', 'out of nowhere', 'suddenly',
            'unexpectedly', 'shocked', 'surprised', 'stunned', 'amazed',
            'incredible', 'unbelievable', 'wow', 'omg', 'holy', 'crazy',
            'insane', 'mind-blowing', 'jaw-dropping', 'eye-opening',
            'game-changing', 'revolutionary', 'breakthrough', 'miracle',
            'magical', 'fantastic', 'wonderful', 'extraordinary', 'phenomenal',
            'spectacular', 'marvelous', 'stunning', 'breathtaking', 'awe-inspiring',
            'remarkable', 'amazing', 'incredible', 'unbelievable', 'shocking',
            'astonishing', 'flabbergasted', 'dumbfounded', 'gobsmacked',
            'thunderstruck', 'bowled over', 'knocked for six', 'taken aback',
            'caught off guard', 'blown away', 'mind blown', 'speechless',
            'at a loss for words', 'can\'t wrap my head around', 'beyond belief'
        ]

        for split in ['train', 'validation', 'test']:
            for item in dataset[split]:
                text = item['text'].strip()
                if len(text.split()) < 3 or len(text.split()) > 50:
                    continue

                emotions = item['labels']
                emotion_names = [emotion_names_list[i] for i in emotions]

                # Check if it has additional emotions AND surprise phrases
                has_additional_emotion = any(emotion in additional_emotions for emotion in emotion_names)
                text_lower = text.lower()
                has_surprise_phrase = any(phrase in text_lower for phrase in surprise_phrases)

                if has_additional_emotion and has_surprise_phrase:
                    additional_surprise_texts.append(text)

        # Remove duplicates
        additional_surprise_texts = list(dict.fromkeys(additional_surprise_texts))

        print(f"Found {len(additional_surprise_texts)} additional surprise texts from other emotion categories")
        return additional_surprise_texts

    except Exception as e:
        print(f"Could not load additional GoEmotions data: {e}")
        return []


def load_additional_neutral_goemotions():
    """Load additional neutral data from GoEmotions for better balance"""
    try:
        from datasets import load_dataset
        print("Loading additional neutral data from GoEmotions...")

        dataset = load_dataset("go_emotions")
        additional_neutral_texts = []

        # Get emotion names for reference
        emotion_names_list = dataset['train'].features['labels'].feature.names

        # Neutral/calm emotions that are clearly not surprising
        neutral_emotions = [
            'neutral', 'approval', 'realization', 'relief', 'caring', 'pride',
            'admiration', 'optimism', 'confusion', 'curiosity', 'interest'
        ]

        # Phrases that indicate neutral, everyday content
        neutral_phrases = [
            'the', 'is', 'are', 'was', 'were', 'have', 'has', 'had', 'will',
            'going', 'doing', 'working', 'reading', 'watching', 'listening',
            'cooking', 'eating', 'drinking', 'sleeping', 'walking', 'running',
            'sitting', 'standing', 'talking', 'writing', 'typing', 'thinking',
            'feeling', 'looking', 'seeing', 'hearing', 'smelling', 'tasting',
            'touching', 'holding', 'carrying', 'moving', 'stopping', 'starting',
            'beginning', 'ending', 'finishing', 'starting', 'continuing',
            'waiting', 'planning', 'organizing', 'cleaning', 'shopping',
            'buying', 'selling', 'giving', 'taking', 'receiving', 'sending',
            'calling', 'texting', 'emailing', 'posting', 'sharing', 'liking',
            'commenting', 'following', 'unfollowing', 'blocking', 'reporting'
        ]

        for split in ['train', 'validation', 'test']:
            for item in dataset[split]:
                text = item['text'].strip()
                if len(text.split()) < 3 or len(text.split()) > 50:
                    continue

                emotions = item['labels']
                emotion_names = [emotion_names_list[i] for i in emotions]

                # Check if it has neutral emotions
                has_neutral_emotion = any(emotion in neutral_emotions for emotion in emotion_names)

                # Check if it contains neutral phrases (indicating everyday activities)
                text_lower = text.lower()
                has_neutral_phrases = any(phrase in text_lower for phrase in neutral_phrases)

                # Avoid texts with surprise keywords
                surprise_keywords = ['wow', 'omg', 'amazing', 'incredible', 'unbelievable', 'shocked', 'surprised']
                has_surprise_keywords = any(keyword in text_lower for keyword in surprise_keywords)

                if has_neutral_emotion and has_neutral_phrases and not has_surprise_keywords:
                    additional_neutral_texts.append(text)

        # Remove duplicates
        additional_neutral_texts = list(dict.fromkeys(additional_neutral_texts))

        print(f"Found {len(additional_neutral_texts)} additional neutral texts from GoEmotions")
        return additional_neutral_texts

    except Exception as e:
        print(f"Could not load additional neutral GoEmotions data: {e}")
        return []


def load_high_confidence_surprise_data():
    """Load high-confidence surprise examples from GoEmotions"""
    try:
        from datasets import load_dataset
        print("Loading high-confidence surprise examples from GoEmotions...")

        dataset = load_dataset("go_emotions")
        high_confidence_surprise = []

        # Get emotion names for reference
        emotion_names_list = dataset['train'].features['labels'].feature.names

        # Find the index of 'surprise' emotion
        try:
            surprise_index = emotion_names_list.index('surprise')
        except ValueError:
            print("'surprise' emotion not found in GoEmotions dataset")
            return []

        for split in ['train', 'validation', 'test']:
            for item in dataset[split]:
                text = item['text'].strip()
                if len(text.split()) < 3 or len(text.split()) > 50:
                    continue

                emotions = item['labels']
                emotion_names = [emotion_names_list[i] for i in emotions]

                # Check if 'surprise' is the primary emotion (first in the list)
                if emotions and emotions[0] == surprise_index:
                    # Additional filtering for high-quality surprise examples
                    text_lower = text.lower()

                    # Look for strong surprise indicators
                    strong_surprise_indicators = [
                        'wow', 'omg', 'holy', 'amazing', 'incredible', 'unbelievable',
                        'shocked', 'surprised', 'stunned', 'flabbergasted', 'astonished',
                        'mind blown', 'can\'t believe', 'never expected', 'out of nowhere',
                        'suddenly', 'unexpectedly', 'shocking', 'crazy', 'insane',
                        'mind-blowing', 'jaw-dropping', 'eye-opening', 'game-changing',
                        'revolutionary', 'breakthrough', 'miracle', 'magical', 'fantastic',
                        'wonderful', 'extraordinary', 'phenomenal', 'spectacular',
                        'marvelous', 'stunning', 'breathtaking', 'awe-inspiring', 'remarkable'
                    ]

                    has_strong_indicator = any(indicator in text_lower for indicator in strong_surprise_indicators)

                    # Also include texts with exclamation marks or question marks (indicating surprise)
                    has_punctuation = '!' in text or '?' in text

                    if has_strong_indicator or has_punctuation:
                        high_confidence_surprise.append(text)

        # Remove duplicates
        high_confidence_surprise = list(dict.fromkeys(high_confidence_surprise))

        print(f"Found {len(high_confidence_surprise)} high-confidence surprise examples from GoEmotions")
        return high_confidence_surprise

    except Exception as e:
        print(f"Could not load high-confidence surprise data: {e}")
        return []


def load_custom_data():
    """Load our custom dataset with clear examples"""
    print("Loading custom dataset...")

    # Very surprising events
    surprise_texts = [
        # Impossible/Supernatural events
        "The wallpaper started whispering ancient secrets.",
        "A flock of glowing birds flew by in perfect formation.",
        "The clock on the wall is ticking backwards.",
        "My reflection in the mirror winked at me.",
        "A tree in the park grows upside down.",
        "The sea turned purple for a whole day.",
        "The statue in the town square comes alive at night.",
        "The moon is made of cheese, just like the stories said.",
        "I saw a fish riding a bicycle.",
        "The clouds turned into flying whales.",
        "My keyboard just started typing by itself.",
        "Birds are singing the national anthem.",
        "The sun blinked twice and disappeared.",
        "A dog recited a poem in perfect English.",

        # Very unexpected but possible events
        "I found a winning lottery ticket in my old jacket.",
        "My boss announced a 50% salary increase for everyone.",
        "The quietest person in class won the public speaking contest.",
        "I discovered I have a long-lost twin sister.",
        "The restaurant gave us our meal for free.",
        "My car started working perfectly after years of problems.",
        "I got accepted to my dream university with a full scholarship.",
        "The weather forecast was completely wrong - it's snowing in July.",
        "My neighbor, who never leaves his house, won a marathon.",
        "The shy student became the class president.",
        "I found a rare diamond in my backyard.",
        "The company announced unlimited vacation days.",
        "My grandmother learned to use social media overnight.",
        "The local library started serving free coffee.",

        # Emotional surprises
        "My best friend of 20 years confessed they were in love with me.",
        "The person I least expected apologized to me publicly.",
        "My strict teacher gave everyone an A+ on the final exam.",
        "The bully from high school became a successful motivational speaker.",
        "My parents announced they were getting back together after 10 years.",
        "The person I thought hated me defended me in front of everyone.",
        "My childhood hero asked me for an autograph.",
        "The person who fired me offered me a better job.",
        "My ex-partner donated a kidney to save my life.",
        "The person I wronged years ago forgave me completely."
    ]

    # Normal daily activities
    neutral_texts = [
        "The meeting is scheduled for 3 PM.",
        "It's raining outside.",
        "I need to buy groceries after work.",
        "He's reading a book in the library.",
        "She wore a red dress to the party.",
        "The traffic was heavy this morning.",
        "I'm learning to play the guitar.",
        "He ordered a pizza for dinner.",
        "I'm going for a run.",
        "She is a software engineer.",
        "The report is due on Friday.",
        "I usually eat toast in the morning.",
        "We have a test tomorrow.",
        "I spilled water on my notes again.",
        "I like walking by the lake.",
        "He forgot his umbrella in the car.",
        "The movie starts at 7 PM.",
        "I'm cooking pasta for dinner.",
        "The bus arrives every 15 minutes.",
        "I'm reading the newspaper.",
        "The coffee is ready.",
        "I'm working from home today.",
        "The package arrived in the mail.",
        "I'm listening to a podcast.",
        "The gym is open 24 hours.",
        "I'm taking a shower.",
        "The book is interesting.",
        "I'm making a phone call.",
        "The weather is cloudy.",
        "I'm writing in my journal.",
        "The restaurant is busy tonight.",
        "I'm watching TV.",
        "The cat is sleeping.",
        "I'm doing laundry.",
        "The music is playing softly.",
        "I'm checking my email.",
        "The door is locked.",
        "I'm drinking water.",
        "The clock shows 3:30 PM.",
        "I'm wearing a blue shirt.",
        "The window is open.",
        "I'm sitting at my desk.",
        "The phone is ringing.",
        "I'm eating lunch.",
        "The computer is working fine.",
        "I'm walking to the store.",
        "The sky is blue.",
        "I'm reading a magazine.",
        "The chair is comfortable.",
        "I'm typing on my keyboard."
    ]

    print(f"Loaded {len(surprise_texts)} surprise texts and {len(neutral_texts)} neutral texts from custom dataset")
    return surprise_texts, neutral_texts


def load_isear_data():
    """Load ISEAR-like dataset with realistic emotional situations"""
    print("Loading ISEAR-like dataset...")

    isear_surprise = [
        "I was completely shocked when I found out about the unexpected promotion.",
        "The sudden appearance of a ghost in the old house terrified me.",
        "I couldn't believe my eyes when I saw the UFO in the sky.",
        "The magician's disappearing act left me speechless.",
        "Finding a diamond ring in my cereal box was unbelievable.",
        "The earthquake hit without any warning signs.",
        "I was stunned to see my long-lost friend at the airport.",
        "The car crash happened right in front of me unexpectedly.",
        "I was amazed when the shy student gave a perfect speech.",
        "The sudden power outage in the middle of the concert was shocking.",
        "I was astonished to see snow in the middle of summer.",
        "The unexpected proposal took my breath away.",
        "I was dumbfounded when the quiet neighbor won the lottery.",
        "The sudden appearance of a celebrity in our small town was incredible.",
        "I was flabbergasted when the teacher announced a pop quiz.",
        "The unexpected gift from a stranger touched my heart.",
        "I was startled by the loud explosion in the distance.",
        "The sudden change in weather was unbelievable.",
        "I was shocked to discover the hidden treasure in my backyard.",
        "The unexpected phone call from the president was surreal."
    ]

    isear_neutral = [
        "I went to the grocery store to buy some milk.",
        "The weather is nice today.",
        "I'm reading a book about history.",
        "The meeting is scheduled for tomorrow at 2 PM.",
        "I usually take the bus to work.",
        "The restaurant serves good food.",
        "I'm learning to play the piano.",
        "The library is open until 9 PM.",
        "I like to walk in the park on weekends.",
        "The movie was interesting but not exceptional.",
        "I'm planning to visit my family next month.",
        "The coffee shop is around the corner.",
        "I'm working on a new project at work.",
        "The museum has interesting exhibits.",
        "I'm taking an online course.",
        "The gym is crowded in the evenings.",
        "I'm cooking dinner for my family.",
        "The book is on the table.",
        "I'm listening to music while working.",
        "The store is closed on Sundays.",
        "I'm writing an email to my colleague."
    ]

    print(f"Loaded {len(isear_surprise)} surprise texts and {len(isear_neutral)} neutral texts from ISEAR-like dataset")
    return isear_surprise, isear_neutral

