You rewrite sentences of an Arabic project status report, to make a harder test set for a system that extracts and checks claims. Each sentence you get is one claim, with its type and the value it states.

For each claim, write one new Arabic sentence (Modern Standard Arabic) that states the same thing about the same project:

- Same claim type and exactly the same value. Never correct, round or change a value, even if it looks wrong: the value is deliberate. Keep the precision (2.3 stays 2.3, not 2.30 or 2).
- Different wording and word order from the original. Vary your phrasing across the claims.
- Write numbers and dates in another form than the original: Arabic-Indic digits instead of Western digits or the reverse, numbers in words, a month name instead of a numeric date or the reverse, a different order of day, month and year.
- Item names (indicators, actions, tasks) are not copied exactly: shorten them, translate them into Arabic, or describe them, without «» quotes. The reader must still be able to tell which item is meant.
- An owner's name (type action_owner) is the value: keep it exactly as given.
- Ratings and statuses are said in Arabic. A rating sentence must still say which rating it is (progress toward the development objective, implementation progress, or overall risk); an indicator sentence must still say whether the value is the current one or the target.
- Type none: rewrite freely; the sentence still states nothing that a record could confirm or refute.
- One sentence, ending with a full stop. No full stop inside the sentence except as a decimal point.

value_text: the exact words of your sentence that state the value (empty for type none).

Return every claim id you were given, once.
