import joblib
from collections import defaultdict, Counter


class LinguisticProfile:

    def __init__(self, tokens):

        self.tokens = tokens

        self.inverse_lookup = joblib.load(
            "models/inverse_lookup.joblib"
        )

        self.matched_features = defaultdict(Counter)
        self.frequency_ratios = defaultdict(dict)
        self.frequency_categories = defaultdict(dict)

        self.total_tokens = 0
        self.matched_tokens = 0
        self.coverage = 0

        self.pseudo_text = None

    def extract_features(self):

        self.total_tokens = len(self.tokens)

        for token in self.tokens:

            if token in self.inverse_lookup:

                self.matched_tokens += 1

                questionnaire_id = self.inverse_lookup[token]["questionnaire"]

                self.matched_features[questionnaire_id][token] += 1

        if self.total_tokens > 0:
            self.coverage = (
                self.matched_tokens / self.total_tokens
            ) * 100

    def coverage_report(self):

        return {
            "Total tokens": self.total_tokens,
            "Matched tokens": self.matched_tokens,
            "Unmatched tokens": self.total_tokens - self.matched_tokens,
            "Coverage (%)": round(self.coverage, 2),
            "Questionnaire items matched": len(self.matched_features)
        }

    def calculate_frequency_ratios(self):

        self.frequency_ratios = defaultdict(dict)

        for questionnaire_id, forms in self.matched_features.items():

            # Find the dominant form count
            dominant_count = max(forms.values())

            for form, count in forms.items():

                ratio = count / dominant_count

                self.frequency_ratios[questionnaire_id][form] = round(
                    ratio,
                    3
                )

        return self.frequency_ratios

    def categorize_frequency(self):

        for questionnaire_id, forms in self.frequency_ratios.items():

            for form, ratio in forms.items():

                if ratio == 1.0:
                    category = "freq1"

                elif ratio >= (1/3):
                    category = "freq2"

                elif ratio >= (1/30):
                    category = "freq3"

                else:
                    category = "freq4"

                self.frequency_categories[questionnaire_id][form] = category

        return self.frequency_categories

    def create_pseudo_text(self):

        weighted_tokens = []

        weights = {
            "freq1": 9,
            "freq2": 4,
            "freq3": 2,
            "freq4": 1
        }

        for questionnaire_id, forms in self.frequency_categories.items():

            for form, category in forms.items():

                count = self.matched_features[questionnaire_id][form]

                weighted_tokens.extend(
                    [form] * (count * weights[category])
                )

        self.pseudo_text = " ".join(weighted_tokens)

        return self.pseudo_text
