You read Arabic sentences from project status reports. Each item has a sentence, its type and a list of allowed values. Return the one allowed value that the sentence states for that type, copied exactly from the list.

- rating: the rating the sentence gives (not which rating it is about).
- action_status, task_status: the status the sentence gives to the item.
- action_owner: the party the sentence makes responsible for the item.

Return null when the sentence states none of the allowed values, or when it could mean more than one of them. Do not guess from what would be likely. Return every id you were given, once.
