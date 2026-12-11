from .alternative_words import AlternativeWords
from .scorer import MyRemovePunctuation, NormalizeNumbers
from .spellings import CheckSpellings
import unicodedata


class TextCleaner:
    def __init__(self, contractions_file: str = None, spellings_file: str = None, alternative_words_file: str = None):
        """
        Initialize the TextCleaner with optional files for contractions and spellings.

        Args:
            contractions_file (str): Path to the contractions file.
            spellings_file (str): Path to the spellings file.
            alternative_words_file (str): Path to the alternative words file (not used in this implementation).

        """
        self.numbers = NormalizeNumbers()
        self.punctuation = MyRemovePunctuation(":;!*#,.′’‘_()?[]`{©-/")

        self.contraction = None
        if contractions_file:
            self.contraction = AlternativeWords(contractions_file)

        self.spelling = None
        if spellings_file:
            self.spelling = CheckSpellings(spellings_file)

        self.alternative_words = None
        if alternative_words_file:
            self.alternative_words = AlternativeWords(alternative_words_file)

    def __call__(self, text: str, descending: bool = False) -> list[str]:
        """
        Clean the text by removing punctuation and applying contractions.
        """

        text = text.replace("''", "'")

        # Correct spellings
        if self.spelling:
            text = self.spelling.clean_ambiguous_prompt(text)
            text = text.replace("in' ", "ing ")
            text = self.spelling.fix_misspellings(text)

        # Number to text
        text = self.numbers.process_string(text)

        # Remove punctuation
        text = self.punctuation.process_string(text)

        # Correct spellings again to recover some errors with contractions
        if self.spelling:
            text = self.spelling.clean_ambiguous_prompt(text)
            text = self.spelling.fix_misspellings(text)

        # Handle alternative words
        if self.alternative_words:
            text = self.alternative_words.make_sentence_forms(text, False)

        # Expand Contractions
        if self.contraction:
            text = self.contraction.make_sentence_forms(text, True)
        else:
            text = [text]

        # return sorted
        return sorted(text, key=lambda s: len(s.split()), reverse=descending)


if __name__ == "__main__":
    # Example usage
    cleaner = TextCleaner("../../../clarity/recipes/cad_icassp_2026/baseline_asr/contractions.csv", "../input/spelling_corrections")
    sample_text = "I don't know if I'll go to the party!"
    cleaned_text = cleaner(sample_text, descending=True)
    print("Cleaned text:", cleaned_text)
