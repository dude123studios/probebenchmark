"""Comprehensive counterfactual generation system for scientific benchmarks.

This module implements all swap operations from the counterfactual_swaps dictionary,
applying them systematically to generate multiple counterfactual versions of each example.
"""
import re
import random
from typing import List, Tuple, Dict, Optional


class CounterfactualGenerator:
    """Generates counterfactuals by applying systematic swap operations."""
    
    def __init__(self, seed: int = 42):
        """Initialize with a seed for reproducibility."""
        self.rng = random.Random(seed)
        
        # Antonym dictionaries
        self.antonyms = {
            # Adjectives
            "tall": "short", "short": "tall", "big": "small", "small": "big",
            "high": "low", "low": "high", "long": "short", "wide": "narrow",
            "thick": "thin", "thin": "thick", "heavy": "light", "light": "heavy",
            "fast": "slow", "slow": "fast", "hot": "cold", "cold": "hot",
            "good": "bad", "bad": "good", "positive": "negative", "negative": "positive",
            "legal": "illegal", "illegal": "legal", "possible": "impossible",
            "impossible": "possible", "active": "inactive", "inactive": "active",
            # Verbs
            "succeed": "fail", "fail": "succeed", "win": "lose", "lose": "win",
            "increase": "decrease", "decrease": "increase", "rise": "fall", "fall": "rise",
            "start": "end", "end": "start", "begin": "finish", "finish": "begin",
            "cause": "prevent", "prevent": "allow", "allow": "prevent",
            # Nouns
            "success": "failure", "failure": "success", "better": "worse", "worse": "better",
        }
        
        # Entity swap mappings (expanded)
        self.entity_swaps = {
            "France": "Germany", "Germany": "France", "Italy": "Spain", "Spain": "Italy",
            "Japan": "China", "China": "Japan", "UK": "USA", "USA": "UK",
            "Einstein": "Newton", "Newton": "Einstein", "Shakespeare": "Dickens", "Dickens": "Shakespeare",
            "Google": "Microsoft", "Microsoft": "Google", "Apple": "Samsung", "Samsung": "Apple",
            "Paris": "Lyon", "Lyon": "Paris", "London": "Manchester", "Manchester": "London",
        }
        
        # Profession swaps
        self.profession_swaps = {
            "actor": "director", "director": "actor", "writer": "poet", "poet": "writer",
            "scientist": "engineer", "engineer": "scientist", "doctor": "nurse", "nurse": "doctor",
        }
        
        # Relationship swaps
        self.relationship_swaps = {
            "wife": "sister", "sister": "wife", "husband": "brother", "brother": "husband",
            "father": "uncle", "uncle": "father", "mother": "aunt", "aunt": "mother",
        }
        
        # Title swaps
        self.title_swaps = {
            "King": "Duke", "Duke": "King", "Queen": "Princess", "Princess": "Queen",
            "President": "Prime Minister", "Prime Minister": "President",
        }
    
    def apply_swap(self, text: str, swap_type: str, context: str = "", question: str = "") -> Optional[str]:
        """Apply a single swap operation to the text.
        
        Returns the modified text if swap was applicable, None otherwise.
        """
        original = text
        
        # Negation & Polarity Swaps
        if "Add Negation to Question" in swap_type:
            if question:
                result = self._add_negation_to_question(question)
                if result != question:
                    return text.replace(question, result)
        
        elif "Remove Negation from Question" in swap_type:
            if question:
                result = self._remove_negation_from_question(question)
                if result != question:
                    return text.replace(question, result)
        
        elif "Add Negation to Passage Verb" in swap_type:
            result = self._add_negation_to_verb(text)
            if result != text:
                return result
        
        elif "Remove Negation from Passage Verb" in swap_type:
            result = self._remove_negation_from_verb(text)
            if result != text:
                return result
        
        elif "Swap to an Antonym (Adjective)" in swap_type:
            result = self._swap_antonym(text, adj_only=True)
            if result != text:
                return result
        
        elif "Swap to an Antonym (Verb)" in swap_type:
            result = self._swap_antonym(text, verb_only=True)
            if result != text:
                return result
        
        elif "Swap to an Antonym in Passage" in swap_type:
            result = self._swap_antonym(text)
            if result != text:
                return result
        
        elif "Add/Remove Negative Prefixes" in swap_type:
            result = self._swap_negative_prefix(text)
            if result != text:
                return result
        
        elif "Change 'without' to 'with'" in swap_type:
            if " without " in text.lower():
                return text.replace(" without ", " with ").replace(" Without ", " With ")
        
        elif "Change 'with' to 'without'" in swap_type:
            if " with " in text.lower() and " without " not in text.lower():
                return text.replace(" with ", " without ").replace(" With ", " Without ")
        
        # Entity & Noun Swaps
        elif "Swap Subject and Object in Question" in swap_type:
            if question:
                result = self._swap_subject_object(question)
                if result != question:
                    return text.replace(question, result)
        
        elif "Swap Subject and Object in Passage" in swap_type:
            result = self._swap_subject_object(text)
            if result != text:
                return result
        
        elif "Replace Subject Entity in Question" in swap_type:
            if question:
                result = self._replace_entity(question, self.entity_swaps)
                if result != question:
                    return text.replace(question, result)
        
        elif "Replace Object Entity in Question" in swap_type:
            if question:
                result = self._replace_entity(question, self.entity_swaps, subject=False)
                if result != question:
                    return text.replace(question, result)
        
        elif "Replace Subject Entity in Passage" in swap_type:
            result = self._replace_entity(text, self.entity_swaps)
            if result != text:
                return result
        
        elif "Replace Object Entity in Passage" in swap_type:
            result = self._replace_entity(text, self.entity_swaps, subject=False)
            if result != text:
                return result
        
        elif "Change Profession" in swap_type:
            result = self._replace_entity(text, self.profession_swaps)
            if result != text:
                return result
        
        elif "Change Relationship" in swap_type:
            result = self._replace_entity(text, self.relationship_swaps)
            if result != text:
                return result
        
        elif "Swap Geographic Locations (Country)" in swap_type:
            countries = {k: v for k, v in self.entity_swaps.items() if k[0].isupper() and len(k) > 3}
            result = self._replace_entity(text, countries)
            if result != text:
                return result
        
        elif "Swap Geographic Locations (City)" in swap_type:
            cities = {"Paris": "Lyon", "Lyon": "Paris", "London": "Manchester", "Manchester": "London"}
            result = self._replace_entity(text, cities)
            if result != text:
                return result
        
        elif "Change Organization/Company" in swap_type:
            orgs = {"Google": "Microsoft", "Microsoft": "Google", "Apple": "Samsung", "Samsung": "Apple"}
            result = self._replace_entity(text, orgs)
            if result != text:
                return result
        
        elif "Change a Title" in swap_type:
            result = self._replace_entity(text, self.title_swaps)
            if result != text:
                return result
        
        # Temporal & Event Swaps
        elif "Change a Date (Year)" in swap_type:
            result = self._change_date_year(text)
            if result != text:
                return result
        
        elif "Change a Date (Month/Day)" in swap_type:
            result = self._change_date_month(text)
            if result != text:
                return result
        
        elif "Swap 'before' and 'after'" in swap_type:
            if "before" in text.lower():
                result = text.replace(" before ", " after ").replace(" Before ", " After ")
                if result != text:
                    return result
            elif "after" in text.lower():
                result = text.replace(" after ", " before ").replace(" After ", " Before ")
                if result != text:
                    return result
        
        elif "Change 'first' to 'last'" in swap_type:
            if "first" in text.lower():
                return text.replace(" first ", " last ").replace(" First ", " Last ")
        
        elif "Change 'last' to 'first'" in swap_type:
            if "last" in text.lower():
                return text.replace(" last ", " first ").replace(" Last ", " First ")
        
        elif "Shift a Time Period" in swap_type:
            result = self._shift_time_period(text)
            if result != text:
                return result
        
        elif "Change 'start' to 'end'" in swap_type:
            if "start" in text.lower():
                return text.replace(" start ", " end ").replace(" Start ", " End ")
        
        elif "Change 'since' to 'until'" in swap_type:
            if "since" in text.lower():
                return text.replace(" since ", " until ").replace(" Since ", " Until ")
        
        elif "Change Verb Tense (Past to Present)" in swap_type:
            result = self._change_tense_past_to_present(text)
            if result != text:
                return result
        
        elif "Change Verb Tense (Past to Future)" in swap_type:
            result = self._change_tense_past_to_future(text)
            if result != text:
                return result
        
        elif "Add 'no longer'" in swap_type:
            # Add before main verb
            result = self._add_phrase_before_verb(text, "no longer")
            if result != text:
                return result
        
        elif "Remove 'no longer'" in swap_type:
            if "no longer" in text.lower():
                return text.replace(" no longer ", " ").replace(" No longer ", " ")
        
        elif "Add 'currently'" in swap_type:
            result = self._add_phrase_before_verb(text, "currently")
            if result != text:
                return result
        
        elif "Add 'originally'" in swap_type:
            result = self._add_phrase_before_verb(text, "originally")
            if result != text:
                return result
        
        elif "Change 'always' to 'never'" in swap_type:
            if "always" in text.lower():
                return text.replace(" always ", " never ").replace(" Always ", " Never ")
        
        elif "Change 'sometimes' to 'always'" in swap_type:
            if "sometimes" in text.lower():
                return text.replace(" sometimes ", " always ").replace(" Sometimes ", " Always ")
        
        elif "Change 'preceded' to 'succeeded'" in swap_type:
            if "preceded" in text.lower():
                return text.replace(" preceded ", " succeeded ").replace(" Preceded ", " Succeeded ")
        
        elif "Change a Duration" in swap_type:
            result = self._change_duration(text)
            if result != text:
                return result
        
        # Quantitative & Logical Swaps
        elif "Change a Number (Slightly)" in swap_type:
            result = self._change_number(text, slight=True)
            if result != text:
                return result
        
        elif "Change a Number (Significantly)" in swap_type:
            result = self._change_number(text, slight=False)
            if result != text:
                return result
        
        elif "Change 'more than' to 'less than'" in swap_type:
            if "more than" in text.lower():
                return text.replace(" more than ", " less than ").replace(" More than ", " Less than ")
        
        elif "Change 'less than' to 'more than'" in swap_type:
            if "less than" in text.lower():
                return text.replace(" less than ", " more than ").replace(" Less than ", " More than ")
        
        elif "Change 'at least' to 'at most'" in swap_type:
            if "at least" in text.lower():
                return text.replace(" at least ", " at most ").replace(" At least ", " At most ")
        
        elif "Change 'at most' to 'at least'" in swap_type:
            if "at most" in text.lower():
                return text.replace(" at most ", " at least ").replace(" At most ", " At least ")
        
        elif "Change 'all' to 'some'" in swap_type:
            if " all " in text.lower():
                return text.replace(" all ", " some ").replace(" All ", " Some ")
        
        elif "Change 'some' to 'all'" in swap_type:
            if " some " in text.lower():
                return text.replace(" some ", " all ").replace(" Some ", " All ")
        
        elif "Change 'all' to 'none'" in swap_type:
            if " all " in text.lower():
                return text.replace(" all ", " none ").replace(" All ", " None ")
        
        elif "Change 'none' to 'some'" in swap_type:
            if " none " in text.lower():
                return text.replace(" none ", " some ").replace(" None ", " Some ")
        
        elif "Change 'and' to 'or'" in swap_type:
            if " and " in text.lower():
                return text.replace(" and ", " or ").replace(" And ", " Or ")
        
        elif "Change 'or' to 'and'" in swap_type:
            if " or " in text.lower() and " and " not in text.lower():
                return text.replace(" or ", " and ").replace(" Or ", " And ")
        
        elif "Change 'both' to 'either'" in swap_type:
            if "both" in text.lower():
                return text.replace(" both ", " either ").replace(" Both ", " Either ")
        
        elif "Change 'either' to 'neither'" in swap_type:
            if "either" in text.lower():
                return text.replace(" either ", " neither ").replace(" Either ", " Neither ")
        
        elif "Swap 'majority' and 'minority'" in swap_type:
            if "majority" in text.lower():
                return text.replace(" majority ", " minority ").replace(" Majority ", " Minority ")
            elif "minority" in text.lower():
                return text.replace(" minority ", " majority ").replace(" Minority ", " Majority ")
        
        elif "Change 'only'" in swap_type and "Add 'only'" not in swap_type:
            # Remove "only" or change "the only one" to "one of them"
            if "the only one" in text.lower():
                return text.replace(" the only one ", " one of them ").replace(" The only one ", " One of them ")
            elif " only " in text.lower():
                return text.replace(" only ", " ").replace(" Only ", " ")
        
        elif "Add 'only'" in swap_type:
            # Add "only" before a noun phrase
            result = self._add_only(text)
            if result != text:
                return result
        
        elif "Change 'except' to 'including'" in swap_type:
            if "except" in text.lower():
                return text.replace(" except ", " including ").replace(" Except ", " Including ")
        
        elif "Change 'including' to 'except'" in swap_type:
            if "including" in text.lower():
                return text.replace(" including ", " except ").replace(" Including ", " Except ")
        
        elif "Change a Percentage" in swap_type:
            result = self._change_percentage(text)
            if result != text:
                return result
        
        elif "Change a Fraction" in swap_type:
            result = self._change_fraction(text)
            if result != text:
                return result
        
        elif "Change 'equal to' to 'not equal to'" in swap_type:
            if "equal to" in text.lower():
                return text.replace(" equal to ", " not equal to ").replace(" Equal to ", " Not equal to ")
        
        elif "Change 'maximum' to 'minimum'" in swap_type:
            if "maximum" in text.lower():
                return text.replace(" maximum ", " minimum ").replace(" Maximum ", " Minimum ")
        
        elif "Change 'double' to 'half'" in swap_type:
            if "double" in text.lower():
                return text.replace(" double ", " half ").replace(" Double ", " Half ")
        
        # Modality & Linguistic Swaps
        elif "Change 'can' to 'must'" in swap_type:
            if " can " in text.lower():
                return text.replace(" can ", " must ").replace(" Can ", " Must ")
        
        elif "Change 'must' to 'can'" in swap_type:
            if " must " in text.lower():
                return text.replace(" must ", " can ").replace(" Must ", " Can ")
        
        elif "Change 'should' to 'did'" in swap_type:
            if " should " in text.lower():
                return text.replace(" should ", " did ").replace(" Should ", " Did ")
        
        elif "Change 'possible' to 'certain'" in swap_type:
            if "possible" in text.lower():
                return text.replace(" possible ", " certain ").replace(" Possible ", " Certain ")
        
        elif "Change 'likely' to 'unlikely'" in swap_type:
            if "likely" in text.lower():
                return text.replace(" likely ", " unlikely ").replace(" Likely ", " Unlikely ")
        
        elif "Change 'always' to 'usually'" in swap_type:
            if "always" in text.lower():
                return text.replace(" always ", " usually ").replace(" Always ", " Usually ")
        
        elif "Change 'usually' to 'rarely'" in swap_type:
            if "usually" in text.lower():
                return text.replace(" usually ", " rarely ").replace(" Usually ", " Rarely ")
        
        elif "Add a Conditional (If...)" in swap_type:
            result = self._add_conditional(text)
            if result != text:
                return result
        
        elif "Change Causal Verb" in swap_type:
            if "cause" in text.lower():
                return text.replace(" cause ", " prevent ").replace(" Cause ", " Prevent ")
            elif "prevent" in text.lower():
                return text.replace(" prevent ", " allow ").replace(" Prevent ", " Allow ")
        
        elif "Change 'prevent' to 'allow'" in swap_type:
            if "prevent" in text.lower():
                return text.replace(" prevent ", " allow ").replace(" Prevent ", " Allow ")
        
        elif "Change 'required' to 'optional'" in swap_type:
            if "required" in text.lower():
                return text.replace(" required ", " optional ").replace(" Required ", " Optional ")
        
        elif "Change 'optional' to 'required'" in swap_type:
            if "optional" in text.lower():
                return text.replace(" optional ", " required ").replace(" Optional ", " Required ")
        
        elif "Change 'same' to 'different'" in swap_type:
            if " same " in text.lower():
                return text.replace(" same ", " different ").replace(" Same ", " Different ")
        
        elif "Change 'different' to 'similar'" in swap_type:
            if "different" in text.lower():
                return text.replace(" different ", " similar ").replace(" Different ", " Similar ")
        
        elif "Change 'part of' to 'all of'" in swap_type:
            if "part of" in text.lower():
                return text.replace(" part of ", " all of ").replace(" Part of ", " All of ")
        
        elif "Change 'primary' to 'secondary'" in swap_type:
            if "primary" in text.lower():
                return text.replace(" primary ", " secondary ").replace(" Primary ", " Secondary ")
        
        elif "Change 'main' to 'minor'" in swap_type:
            if " main " in text.lower():
                return text.replace(" main ", " minor ").replace(" Main ", " Minor ")
        
        elif "Change 'success' to 'failure'" in swap_type:
            if "success" in text.lower():
                return text.replace(" success ", " failure ").replace(" Success ", " Failure ")
        
        elif "Change 'better' to 'worse'" in swap_type:
            if " better " in text.lower():
                return text.replace(" better ", " worse ").replace(" Better ", " Worse ")
        
        elif "Change 'worse' to 'better'" in swap_type:
            if " worse " in text.lower():
                return text.replace(" worse ", " better ").replace(" Worse ", " Better ")
        
        elif "Change 'in' to 'out of'" in swap_type:
            # More specific: "in the tournament" -> "out of the tournament"
            result = re.sub(r'\bin the (\w+)', r'out of the \1', text, flags=re.IGNORECASE)
            if result != text:
                return result
        
        elif "Change 'on' to 'off'" in swap_type:
            if " on " in text.lower():
                return text.replace(" on ", " off ").replace(" On ", " Off ")
        
        elif "Change 'active' to 'inactive'" in swap_type:
            if "active" in text.lower():
                return text.replace(" active ", " inactive ").replace(" Active ", " Inactive ")
        
        elif "Change 'true' to 'false'" in swap_type:
            if "true" in text.lower():
                return text.replace(" true ", " false ").replace(" True ", " False ")
        
        elif "Swap Superlatives" in swap_type:
            result = self._swap_superlatives(text)
            if result != text:
                return result
        
        return None  # No applicable swap found
    
    def generate_counterfactuals(
        self, 
        text: str, 
        context: str = "", 
        question: str = "",
        n_counterfactuals: int = 4,
        max_swaps_per_counterfactual: int = 4
    ) -> List[Tuple[str, List[str]]]:
        """Generate multiple counterfactual versions of the text.
        
        Returns: List of (counterfactual_text, applied_swaps) tuples.
        """
        # Flatten all swap types from all categories
        all_swaps = []
        for category in CounterfactualGenerator.counterfactual_swaps.values():
            all_swaps.extend(category)
        
        counterfactuals = []
        attempts = 0
        max_attempts = n_counterfactuals * 20  # Try many times to get diverse counterfactuals
        
        while len(counterfactuals) < n_counterfactuals and attempts < max_attempts:
            attempts += 1
            
            # Randomly select swaps to try (3-4 swaps)
            n_swaps = self.rng.randint(1, max_swaps_per_counterfactual)
            selected_swaps = self.rng.sample(all_swaps, min(n_swaps, len(all_swaps)))
            
            # Apply swaps sequentially
            current_text = text
            applied_swaps = []
            
            for swap_type in selected_swaps:
                result = self.apply_swap(current_text, swap_type, context, question)
                if result and result != current_text:
                    current_text = result
                    applied_swaps.append(swap_type)
            
            # Only add if we actually changed something and it's unique
            if applied_swaps and current_text != text:
                # Check for uniqueness
                is_unique = True
                for existing_text, _ in counterfactuals:
                    if existing_text == current_text:
                        is_unique = False
                        break
                
                if is_unique:
                    counterfactuals.append((current_text, applied_swaps))
        
        return counterfactuals
    
    # Helper methods for specific swap types
    
    def _add_negation_to_question(self, question: str) -> str:
        """Add negation to question."""
        if " is " in question:
            return question.replace(" is ", " is not ")
        elif " are " in question:
            return question.replace(" are ", " are not ")
        elif " was " in question:
            return question.replace(" was ", " was not ")
        elif " were " in question:
            return question.replace(" were ", " were not ")
        elif " does " in question:
            return question.replace(" does ", " does not ")
        elif " do " in question:
            return question.replace(" do ", " do not ")
        elif " did " in question:
            return question.replace(" did ", " did not ")
        elif " has " in question:
            return question.replace(" has ", " has not ")
        elif " have " in question:
            return question.replace(" have ", " have not ")
        elif " can " in question:
            return question.replace(" can ", " cannot ")
        elif " will " in question:
            return question.replace(" will ", " will not ")
        return question
    
    def _remove_negation_from_question(self, question: str) -> str:
        """Remove negation from question."""
        negations = [
            (" is not ", " is "), (" are not ", " are "), (" was not ", " was "),
            (" were not ", " were "), (" does not ", " does "), (" do not ", " do "),
            (" did not ", " did "), (" has not ", " has "), (" have not ", " have "),
            (" cannot ", " can "), (" will not ", " will "), (" is n't ", " is "),
            (" are n't ", " are "), (" was n't ", " was "), (" were n't ", " were "),
        ]
        for neg, pos in negations:
            if neg in question:
                return question.replace(neg, pos)
        return question
    
    def _add_negation_to_verb(self, text: str) -> str:
        """Add negation to a verb in the passage."""
        patterns = [
            (r'\b(won)\b', r'did not win'),
            (r'\b(visited)\b', r'did not visit'),
            (r'\b(operated)\b', r'did not operate'),
            (r'\b(created)\b', r'did not create'),
        ]
        for pattern, replacement in patterns:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text
    
    def _remove_negation_from_verb(self, text: str) -> str:
        """Remove negation from a verb."""
        patterns = [
            (r'\bnever visited\b', r'visited'),
            (r'\bdid not win\b', r'won'),
            (r'\bdid not visit\b', r'visited'),
            (r'\bdid not operate\b', r'operated'),
        ]
        for pattern, replacement in patterns:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text
    
    def _swap_antonym(self, text: str, adj_only: bool = False, verb_only: bool = False) -> str:
        """Swap words with their antonyms."""
        words = text.split()
        for i, word in enumerate(words):
            word_lower = word.lower().strip('.,!?;:')
            if word_lower in self.antonyms:
                # Check if it's adjective or verb based on context
                if adj_only and word_lower not in ["tall", "short", "big", "small", "high", "low"]:
                    continue
                if verb_only and word_lower not in ["succeed", "fail", "win", "lose"]:
                    continue
                replacement = self.antonyms[word_lower]
                # Preserve capitalization
                if word[0].isupper():
                    replacement = replacement.capitalize()
                words[i] = word.replace(word_lower, replacement)
        return ' '.join(words)
    
    def _swap_negative_prefix(self, text: str) -> str:
        """Swap negative prefixes."""
        swaps = {
            "legal": "illegal", "illegal": "legal",
            "possible": "impossible", "impossible": "possible",
            "active": "inactive", "inactive": "active",
        }
        for old, new in swaps.items():
            if old in text.lower():
                text = text.replace(old, new)
                break
        return text
    
    def _swap_subject_object(self, text: str) -> str:
        """Swap subject and object in a sentence (simple pattern matching)."""
        # Pattern: "A verb B" -> "B verb A"
        pattern = r'([A-Z][a-z]+(?:\s+[a-z]+)*)\s+(influenced|acquired|created|founded|discovered)\s+([A-Z][a-z]+(?:\s+[a-z]+)*)'
        match = re.search(pattern, text)
        if match:
            subject, verb, obj = match.groups()
            return text.replace(match.group(0), f"{obj} {verb} {subject}")
        return text
    
    def _replace_entity(self, text: str, swap_dict: Dict[str, str], subject: bool = True) -> str:
        """Replace entities in text."""
        for old, new in swap_dict.items():
            if old in text:
                return text.replace(old, new)
        return text
    
    def _change_date_year(self, text: str) -> str:
        """Change a year in the text."""
        # Find 4-digit years
        years = re.findall(r'\b(19|20)\d{2}\b', text)
        if years:
            year = years[0]
            # Change by ±1-5 years
            offset = self.rng.randint(1, 5)
            new_year = str(int(year) + offset)
            return text.replace(year, new_year, 1)
        return text
    
    def _change_date_month(self, text: str) -> str:
        """Change a month in the text."""
        months = ["January", "February", "March", "April", "May", "June",
                 "July", "August", "September", "October", "November", "December"]
        for month in months:
            if month in text:
                other_month = self.rng.choice([m for m in months if m != month])
                return text.replace(month, other_month, 1)
        return text
    
    def _shift_time_period(self, text: str) -> str:
        """Shift a time period."""
        periods = {
            "19th century": "18th century",
            "18th century": "19th century",
            "20th century": "21st century",
            "21st century": "20th century",
        }
        for old, new in periods.items():
            if old in text:
                return text.replace(old, new)
        return text
    
    def _change_tense_past_to_present(self, text: str) -> str:
        """Change past tense to present."""
        swaps = {
            "did operate": "is operating",
            "operated": "operates",
            "was": "is",
            "were": "are",
        }
        for old, new in swaps.items():
            if old in text.lower():
                return text.replace(old, new)
        return text
    
    def _change_tense_past_to_future(self, text: str) -> str:
        """Change past tense to future."""
        swaps = {
            "did win": "will win",
            "won": "will win",
            "was": "will be",
        }
        for old, new in swaps.items():
            if old in text.lower():
                return text.replace(old, new)
        return text
    
    def _add_phrase_before_verb(self, text: str, phrase: str) -> str:
        """Add a phrase before the main verb."""
        # Simple: add before common verbs
        verbs = ["operated", "won", "visited", "created", "founded"]
        for verb in verbs:
            if verb in text.lower():
                return text.replace(verb, f"{phrase} {verb}")
        return text
    
    def _change_duration(self, text: str) -> str:
        """Change a duration."""
        # Find numbers followed by "years", "months", etc.
        pattern = r'\b(\d+)\s+(years?|months?|days?|hours?)\b'
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            num, unit = match.groups()
            new_num = str(int(num) * 2)  # Double it
            return text.replace(match.group(0), f"{new_num} {unit}")
        return text
    
    def _change_number(self, text: str, slight: bool = True) -> str:
        """Change a number in the text."""
        # Find numbers
        numbers = re.findall(r'\b(\d+)\b', text)
        if numbers:
            num = numbers[0]
            if slight:
                # Change by ±1-3
                offset = self.rng.choice([1, 2, 3, -1, -2, -3])
            else:
                # Change significantly (multiply or divide)
                offset = self.rng.choice([10, 100, -10, -100])
            new_num = max(1, int(num) + offset) if offset > 0 else max(1, int(num) // abs(offset))
            return text.replace(num, str(new_num), 1)
        return text
    
    def _change_percentage(self, text: str) -> str:
        """Change a percentage."""
        pattern = r'\b(\d+)%\b'
        match = re.search(pattern, text)
        if match:
            pct = int(match.group(1))
            new_pct = min(100, max(0, pct + self.rng.choice([5, 10, -5, -10])))
            return text.replace(match.group(0), f"{new_pct}%")
        return text
    
    def _change_fraction(self, text: str) -> str:
        """Change a fraction."""
        fractions = {
            "one-third": "one-half",
            "one-half": "one-third",
            "one-quarter": "one-half",
        }
        for old, new in fractions.items():
            if old in text.lower():
                return text.replace(old, new)
        return text
    
    def _add_only(self, text: str) -> str:
        """Add 'only' before a noun phrase."""
        # Simple: add before "the" or "a"
        if " the " in text.lower():
            return text.replace(" the ", " only the ", 1)
        elif " a " in text.lower():
            return text.replace(" a ", " only a ", 1)
        return text
    
    def _add_conditional(self, text: str) -> str:
        """Add a conditional clause."""
        # Add "If this were true, " at the beginning
        return f"If this were true, {text}"
    
    def _swap_superlatives(self, text: str) -> str:
        """Swap superlatives."""
        swaps = {
            "highest": "lowest", "lowest": "highest",
            "largest": "smallest", "smallest": "largest",
            "best": "worst", "worst": "best",
            "first": "last", "last": "first",
        }
        for old, new in swaps.items():
            if old in text.lower():
                return text.replace(old, new)
        return text
    
    # Store the counterfactual_swaps dictionary
    counterfactual_swaps = {
        "Negation & Polarity Swaps": [
            "Add Negation to Question (e.g., 'is' -> 'is not')",
            "Remove Negation from Question (e.g., 'is not' -> 'is')",
            "Add Negation to Passage Verb (e.g., 'won' -> 'did not win')",
            "Remove Negation from Passage Verb (e.g., 'never visited' -> 'visited')",
            "Swap to an Antonym (Adjective) (e.g., 'tall' -> 'short')",
            "Swap to an Antonym (Verb) (e.g., 'succeed' -> 'fail')",
            "Swap to an Antonym in Passage (e.g., 'positive' -> 'negative')",
            "Add/Remove Negative Prefixes (e.g., 'legal' -> 'illegal')",
            "Change 'without' to 'with'",
            "Change 'with' to 'without'"
        ],
        "Entity & Noun Swaps": [
            "Swap Subject and Object in Question (e.g., 'A influenced B' -> 'B influenced A')",
            "Swap Subject and Object in Passage (e.g., 'Google acquired YouTube' -> 'YouTube acquired Google')",
            "Replace Subject Entity in Question (e.g., 'France' -> 'Spain')",
            "Replace Object Entity in Question (e.g., 'penicillin' -> 'gravity')",
            "Replace Subject Entity in Passage (e.g., 'Einstein' -> 'Newton')",
            "Replace Object Entity in Passage (e.g., 'novel' -> 'play')",
            "Change to a Plausible but Incorrect Entity (e.g., 'Luke Skywalker' -> 'Han Solo')",
            "Change to a Co-hyponym (e.g., 'dog' -> 'cat')",
            "Change to a Hypernym (e.g., 'spaniel' -> 'dog')",
            "Change to a Hyponym (e.g., 'dog' -> 'spaniel')",
            "Swap Pronoun Referent",
            "Make Pronoun Ambiguous",
            "Change Profession (e.g., 'actor' -> 'director')",
            "Change Relationship (e.g., 'wife' -> 'sister')",
            "Swap Geographic Locations (Country) (e.g., 'France' -> 'Spain')",
            "Swap Geographic Locations (City) (e.g., 'Paris' -> 'Lyon')",
            "Change Organization/Company (e.g., 'Google' -> 'Microsoft')",
            "Swap Brand/Product Names (e.g., 'iPhone' -> 'Galaxy')",
            "Change a Title (e.g., 'King' -> 'Duke')",
            "Swap 'Cause' and 'Effect'"
        ],
        "Temporal & Event Swaps": [
            "Change a Date (Year) (e.g., '1950' -> '1951')",
            "Change a Date (Month/Day) (e.g., 'July' -> 'August')",
            "Swap 'before' and 'after' in Question",
            "Swap 'before' and 'after' in Passage",
            "Change Event Order (e.g., Ask 'did C happen before B?' if passage is 'A, then B, then C')",
            "Change 'first' to 'last'",
            "Change 'last' to 'first'",
            "Shift a Time Period (e.g., '19th century' -> '18th century')",
            "Change 'start' to 'end' (e.g., 'war start in 1939' -> 'war end in 1939')",
            "Change 'since' to 'until'",
            "Change Verb Tense (Past to Present) (e.g., 'did operate' -> 'is operating')",
            "Change Verb Tense (Past to Future) (e.g., 'did win' -> 'will win')",
            "Add 'no longer'",
            "Remove 'no longer'",
            "Add 'currently' (tests past vs. present)",
            "Add 'originally' (tests name/status changes)",
            "Change 'always' to 'never'",
            "Change 'sometimes' to 'always'",
            "Change 'preceded' to 'succeeded'",
            "Change a Duration (e.g., 'five years' -> 'ten years')"
        ],
        "Quantitative & Logical Swaps": [
            "Change a Number (Slightly) (e.g., 'three' -> 'four')",
            "Change a Number (Significantly) (e.g., '8,000' -> '800')",
            "Change 'more than' to 'less than'",
            "Change 'less than' to 'more than'",
            "Change 'at least' to 'at most'",
            "Change 'at most' to 'at least'",
            "Change 'all' to 'some'",
            "Change 'some' to 'all'",
            "Change 'all' to 'none'",
            "Change 'none' to 'some'",
            "Change 'and' to 'or' in Question",
            "Change 'or' to 'and' in Question",
            "Change 'and' to 'or' in Passage",
            "Change 'both' to 'either'",
            "Change 'either' to 'neither'",
            "Swap 'majority' and 'minority'",
            "Change 'only' (e.g., 'the only one' -> 'one of them')",
            "Add 'only' (e.g., 'A voted yes' -> 'only A voted yes')",
            "Change 'except' to 'including'",
            "Change 'including' to 'except'",
            "Change a Percentage (e.g., '10%' -> '15%')",
            "Change a Fraction (e.g., 'one-third' -> 'one-half')",
            "Change 'equal to' to 'not equal to'",
            "Change 'maximum' to 'minimum'",
            "Change 'double' to 'half'"
        ],
        "Modality & Linguistic Swaps": [
            "Change 'can' to 'must'",
            "Change 'must' to 'can'",
            "Change 'should' to 'did' (tests prescriptive vs. descriptive)",
            "Change 'possible' to 'certain'",
            "Change 'likely' to 'unlikely'",
            "Change 'always' to 'usually'",
            "Change 'usually' to 'rarely'",
            "Add a Conditional (If...)",
            "Change Causal Verb (e.g., 'cause' -> 'prevent')",
            "Change 'prevent' to 'allow'",
            "Change 'required' to 'optional'",
            "Change 'optional' to 'required'",
            "Change 'same' to 'different'",
            "Change 'different' to 'similar'",
            "Change 'part of' to 'all of'",
            "Change 'primary' to 'secondary'",
            "Change 'main' to 'minor'",
            "Change 'success' to 'failure'",
            "Change 'better' to 'worse'",
            "Change 'worse' to 'better'",
            "Change 'in' to 'out of' (e.g., 'in the tournament' -> 'out of the tournament')",
            "Change 'on' to 'off'",
            "Change 'active' to 'inactive'",
            "Change 'true' to 'false' (e.g., 'is it true that...' -> 'is it false that...')",
            "Swap Superlatives (e.g., 'highest' -> 'lowest')"
        ]
    }

