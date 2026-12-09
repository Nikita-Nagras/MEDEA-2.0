import re

class METext:
    def __init__(self, raw_text: str):
        self.raw_text = raw_text
        self.cleaned_text = None
        self.tokens = None
        self.ngrams = None

    def clean(self):
        text = self.raw_text

        # Remove unwanted lines before flattening the text
        lines = text.splitlines()

        cleaned_lines = []

        for line in lines:
            stripped = line.strip()

            # Skip empty lines
            if not stripped:
                continue

            # Remove lines containing only numbers
            if re.fullmatch(r"\d+", stripped):
                continue

            # Remove lines containing only one word
            if len(stripped.split()) == 1:
                continue

            # Remove lines written entirely in capital letters
            letters = re.findall(r"[A-Za-z]", stripped)

            if letters and all(
                letter.isupper()
                for letter in letters
            ):
                continue

            cleaned_lines.append(line)

        text = "\n".join(cleaned_lines)

        # Convert to lowercase
        text = text.lower()

        # Replace line breaks with spaces
        text = text.replace("\n", " ")

        # Remove folio references
        text = re.sub(r'on leaf\d+(?:,\w+)?', '', text)

        # Remove bracketed editorial notes
        text = re.sub(r'\[.*?\]', '', text)

        # Remove section headers like "§ 1. ..."
        text = re.sub(r'§\s*\d+.*?\.', '', text)

        # Remove editorial page headers like "PAGE 12"
        text = re.sub(r"\bpage\s*\d+\b", "", text)

        text = re.sub(
            r"\bcapitulum\s+(?:[ivxlcdm]+|\d+)\b",
            "",
            text
        )
        # Remove line references like "Line343", "Line 343", etc.
        text = re.sub(r"\bline\s*\d+\b", "", text)

        # Remove "View Page"
        text = re.sub(r"\bview\s+page\b", "", text)

        # Remove editorial heading "description"
        text = re.sub(r"\bdescription\b", "", text)

        # Remove odd separators
        text = text.replace("//", " ")

        # Replace editorial line markers with spaces
        text = text.replace("/", " ")

        # Remove pilcrow symbols but preserve word boundaries
        text = text.replace("¶", " ")

        # Remove numbers
        text = re.sub(r"\b\d+\b", "", text)

        # Remove punctuation
        text = re.sub(r"[^\w\s]", "", text)

        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text)

        self.cleaned_text = text.strip()

        return self.cleaned_text

    def tokenize(self):
        if self.cleaned_text is None:
            self.clean()

        self.tokens = self.cleaned_text.split()

        return self.tokens

    def ngramize(self, n_values=(3, 4)):
        if self.tokens is None:
            self.tokenize()

        self.ngrams = {}

        for token in self.tokens:

            padded = f" {token} "

            token_ngrams = []

            for n in n_values:

                for i in range(len(padded) - n + 1):
                    token_ngrams.append(
                        padded[i:i+n]
                    )

            self.ngrams[token] = token_ngrams

        return self.ngrams
