import re


class CheckSpellings:
    """
    Class to check and correct common misspellings in text based on a provided dictionary.
    """
    def __init__(self, spellings_file: str):
        """
        Constructor

        Args:
            spellings_file (str): Path to the CSV file with common misspellings.
        """
        self.spellings = {}
        with open(spellings_file, "r") as f:
            for line in f:
                parts = line.strip().split(",", 1)
                if len(parts) == 2:
                    self.spellings[parts[0].lower()] = parts[1].lower()
                else:
                    self.spellings[parts[0].lower()] = ""

    def fix_misspellings(self, text: str) -> str:
        """
        Fix common misspellings in the text based on a provided dictionary.
        Replace whole words, even when surrounded by punctuation.
        Args:
            text (str): Input text to be corrected.
        Returns:
            str: Corrected text.
        """

        # def replace_word(match):
        #     word = match.group(0)
        #     return self.spellings.get(word.lower(), word)

        def replace_word(match):
            word = match.group(0)
            stripped = word.strip("'")
            return self.spellings.get(stripped.lower(), stripped)

        # Match word-like tokens including punctuation like (), [], etc.
        # This will match (something), 'hello', etc.
        pattern = r"[^\s]+"
        corrected_text = re.sub(pattern, replace_word, text)
        return corrected_text

    @staticmethod
    def clean_ambiguous_prompt(text: str) -> str:
        # Fix mojibake: UTF-8 bytes misread as Latin-1
        try:
            text = text.encode('latin-1').decode('utf-8')
        except (UnicodeDecodeError, UnicodeEncodeError):
            pass

        # Normalise unicode quotes/apostrophes to ASCII
        text = text.replace('\u2019', "'").replace('\u2018', "'")
        text = text.replace('\u201c', '"').replace('\u201d', '"')

        # Strip symbols
        text = text.replace('\u20ac', '')  # €
        text = text.replace('\u2122', '')  # ™

        # Replace multiple question marks with spaced ones
        text = re.sub(r"\?{2,}", lambda m: " ".join("?" * len(m.group(0))), text)

        # Remove all asterisks
        text = text.replace("*", "")

        # Merge split contractions like "I 'VE" → "I'VE", "WE 'RE" → "WE'RE"
        CONTRACTION_SUFFIXES = r"(ve|re|ll|d|s|m|t)"
        text = re.sub(rf"\b(\w+)\s+'{CONTRACTION_SUFFIXES}\b", r"\1'\2", text, flags=re.IGNORECASE)

        return text


if __name__ == "__main__":
    checker = CheckSpellings("../input/spelling_corrections")

    # Example usage
    sample_text = "misspell of usless and wasnt"
    corrected_text = checker.fix_misspellings(sample_text)
    print("Corrected Text:", corrected_text)

    ambiguous_text = "?? *the dog* ??"
    cleaned_text = checker.clean_ambiguous_prompt(ambiguous_text)
    print("Cleaned Text:", cleaned_text)
