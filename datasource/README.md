# Data Source

This directory stores the original programming tasks used by the student-agent pilot.

## Current contents

- `tasks.json`: JSON task records.

## Task schema

Each task should contain:

- `task_id`: stable unique identifier
- `title`: short task name
- `prompt`: original task prompt or source code
- `target_type`: task format, for example code completion or code debugging
- `answer`: reference answer or link to an answer artifact
- `analysis`: explanation of the solution
- `primary_kcs`: primary knowledge components assessed by the task
- `related_kcs`: supporting knowledge components
- `prerequisites`: knowledge expected before attempting the task
- `difficulty`: foundation, medium, or challenge
- `difficulty_rank`: numeric rank for sorting
- `foundational`: whether the task belongs to a foundational task set
- `estimated_time_minutes`: expected duration
- `source_label`: provenance label

`source_label` is important for demonstrations and prevents original, generated, or illustrative tasks from being presented as identical.
