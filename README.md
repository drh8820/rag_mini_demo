# Permission-Aware Team Knowledge Retrieval System 

This project answers questions about Python packaging discussions archived on the `distutils-sig` mailing list, including discussions about PEP 440. Each user belongs to a set of channels. When a user asks a question, the system searches those channels for relevant discussion threads, generates an answer, and checks whether the cited messages support each claim.

The system retrieves **threads** to preserve the context of a discussion and cites **individual messages** so readers can trace a claim to its source. If only some claims pass verification, the pipeline makes one more attempt using the evidence associated with the accepted claims.

## 1. Environment

I'm running the program on my laptop with Windows 11, x64. I used VS Code for development.

### 1.1 Python Environment

I used miniforge to create an virtual environment.

Python version: `Python 3.12.15`

To install dependencies, create an environment with this python version and install dependencies inside `requirements.txt`.

```
pip install -r requirements.txt
```



### 1.2 PostgreSQL + pgvector

I used `.exe` method to install PostgreSQL18 from https://www.postgresql.org/download/. I also installed pgAdmin for having an UI for management.

I than installed pgvector by first install **Visual Studio Build Tools** with **Desktop development using C++**. Than in the **admin-permissioned** **x64 Native Tools Command Prompt**, executes:

```
set "PGROOT=D:\PostgreSQL\18"
cd /d "%TEMP%"
git clone --branch v0.8.7 https://github.com/pgvector/pgvector.git
cd pgvector
nmake /F Makefile.win
nmake /F Makefile.win install
```

And than activate the pgvector inside PostgreSQL:

```
CREATE EXTENSION IF NOT EXISTS vector;

SELECT extname, extversion
FROM pg_extension
WHERE extname = 'vector';
```

#### 1.2.1 Schema

Create the tables by using `pep_schema.sql`



### 1.3 Hugging face API

Needs a hugging face token(**Settings → Access Tokens → Create new token**) and input that in `.env` file as a string.



## 2 Project structure

| Component               | Main files                                                   | Role                                                         | Usage                                                        |
| ----------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| mailbox materials       | `./pep_440_duration_mailbox`                                 | These are the mailbox files that contains the PEP440 discussions as while as other pep discussions. | They are the data for the whole pipeline                     |
| spike of validator      | `./spike_validator/*`                                        | To test whether the validator is reliable for labelling whether a claim is supported by a citation. | This spike uses a seperate mbox file of  2013-April. Run `spike_validator.py` to check the results. |
| Archive preparation     | `util_1` through `util_6`                                    | Merge mailbox files, extract individual messages, rebuild and split discussion threads, and assign messages to threads and threads to channels. | Start to run from `util_1`, the extracted threads and messages would appear under by `./pep_440_mbox_thread_messages`. |
| Embedding and storage   | `util_7` through `util_9`, `embedding_model_config.py`, `pep_schema.sql` | Generate a 768-dimensional embedding for each thread and load threads and messages into PostgreSQL with pgvector. The schema also records users, channels, and channel memberships. |                                                              |
| Retrieval and answering | `pipeline.py`                                                | Take a user ID and a question, embed the question, retrieve relevant threads from accessible channels, and use their messages to generate and verify an answer. |                                                              |
| Output and inspection   | `pipeline_output.py`, `pipeline_runs/`                       | Format the final answer with message citations and save run records for inspecting how the pipeline reached its result. |                                                              |
| Channel mapping         | `channels.json`                                              | Defines the thread  - channel and user - channel mapping for `util_6` | Can modify the thread-channel mapping and user permission of channels used for `util_6`, but not for what's in `channel_members` table in PostgreSQL. So remember to change both this json file and data in table if you wants to do a different mapping. |
| Thread cut points       | `cut_points.json`                                            | Defines the id of message in each thread that were used to cut a thread into two(or more) so they don't surpass 8150 token. | Can be modified                                              |



## 3 QuickStart

### 1. Configure the environment

Run the following commands from the project root in PowerShell after activating the Python environment described in the Environment section.

```
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and set `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, and `PGPASSWORD` for your PostgreSQL instance. The example configuration uses a local database named `corpus` on port `5432`. Set `HF_TOKEN` to your Hugging Face access token. The project computes embeddings locally and uses the Hugging Face Inference Router for answer generation and verification.

### 2. Initialize the database and demo permissions

Once pgvector is installed, create a database named `corpus` in pgAdmin, or use the database name you set in `PGDATABASE`. Open the Query Tool **for that database** and execute `pep_schema.sql`. This enables the `vector` extension and creates the tables.

For a fresh database, run the following SQL in the same Query Tool to populate the channels, users, and memberships defined in `pep_440_mbox_thread_messages/channels.json`.

```
BEGIN;

INSERT INTO channels (channel_id, channel_name) VALUES
    ('standards',  '#packaging-standards'),
    ('tooling',    '#tooling'),
    ('pypi-infra', '#pypi-infra'),
    ('help',       '#help');

INSERT INTO users (user_id, user_name) VALUES
    (1, 'alice'),
    (2, 'bob'),
    (3, 'carol');

INSERT INTO channel_members (user_id, channel_id) VALUES
    (1, 'standards'), (1, 'tooling'), (1, 'pypi-infra'), (1, 'help'),
    (2, 'tooling'),   (2, 'pypi-infra'), (2, 'help'),
    (3, 'standards'), (3, 'help');

COMMIT;
```

The preparation scripts use `channels.json` to assign each thread to a channel. At query time, PostgreSQL’s `channel_members` table determines which channels the user can search. To change an existing user’s access, update that table.

### 3. Prepare and import the archive

Run these scripts in order from the project root. Complete this step once for the supplied archive.

```
# Merge the mailboxes, extract messages, and reconstruct discussion threads.
python util_1_merge_mboxes.py
python util_2_extract_mbox_messages.py
python util_3_rebuild_threads.py

# Split long threads and assign messages to threads and threads to channels.
python util_4_split_threads.py
python util_5_assign_message_thread_ids.py
python util_6_assign_thread_channel_ids.py

# Generate thread embeddings, then import threads and messages into PostgreSQL.
python util_7_embedding_w_subject.py
python util_8_insert_postgresql_thread_data.py
python util_9_insert_postgresql_message_data.py
```

The scripts read the raw mailboxes from `pep_440_duration_mailbox/` and write the processed JSON files to `pep_440_mbox_thread_messages/`. The import order matters because each thread references a channel and each message references a thread.

### 4. Run a query and inspect the answer

Set `id` and `question` near the top of `pipeline.py`. The default example asks a question as Alice.

```
id = 1
question = "Why could local version identifiers not be used in wheel filenames?"
```

Run the pipeline from the project root.

```
python pipeline.py
```

Open `report.txt` in the new `pipeline_runs/<run>/` directory to read the answer. For example, a saved run includes the following claim about the historical discussion. The `[1]` refers to a message listed under **Sources** in the same report.

> Paul Moore stated that this dash clashes with the separator for the different parts in a wheel filename. [1]

The same directory contains `answer.json` for the structured answer and citations, and `request.json` for the retrieved threads and verification results. To ask another question, edit `question` and rerun `pipeline.py`. To see how permissions affect retrieval, keep the question and change `id` from `1` to `2`. Alice can search `#packaging-standards`, while Bob’s search covers only `#tooling`, `#pypi-infra`, and `#help`.
