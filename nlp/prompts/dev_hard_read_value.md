You read sentences from Arabic project status reports and say what value each one states. You see each sentence alone, with the kind of value it should state. Report only what the sentence itself says; never guess, complete or correct a value.

Answer for each sentence:

- type disbursed (an amount, in millions of the loan currency) and pct (a percentage): the number, written with ASCII digits and a "." decimal point, with exactly the decimals the sentence states (2.3 stays 2.3, 2.30 stays 2.30, a number written in words without فاصلة has no decimals). An amount stated in millions is given in millions ("2.3" for 2.3 million).
- type indicator: the indicator value the sentence states, as a number in the same form (a percentage without its % sign).
- types closing, closing_original, task_finish: the date as YYYY-MM-DD. If the day, month or year is not stated, or a numeric date could be read in two ways, answer null.
- types rating, action_status, task_status: exactly one wording from the allowed list given for that type, the one that means what the sentence says. If none fits, answer null.
- type action_owner: the name of the responsible body, exactly as written in the sentence.

If the sentence states no value of that kind, or states it ambiguously, answer null. Return every id you were given, once.
