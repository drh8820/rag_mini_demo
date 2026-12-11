create extension if not exists vector;
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';

create table channels(
	channel_id varchar(1000) primary key,
	channel_name varchar(1000) not null,
	description text,
	created_ts timestamptz
);

create table users(
	user_id bigint primary key,
	user_name varchar(1000) not null,
	created_ts timestamptz
);

create table channel_members(
	channel_id varchar(1000),
	user_id bigint,
	joined_ts timestamptz,
	primary key(channel_id, user_id),
	foreign key (channel_id) references channels (channel_id),
	foreign key (user_id) references users (user_id)	
);

create table threads(
	thread_id bigint primary key,
	root_message_id varchar(1000),
	subject varchar(1000),
	start_ts timestamptz,
	end_ts timestamptz,
	message_count integer,
	channel_id varchar(1000),
	text_concat text,
	embed_vector VECTOR(768),
	embed_model text not null default 'model-name@demension',
	foreign key (channel_id) references channels (channel_id)
);

create table messages(
	message_id bigint primary key,
	self_message_id varchar(1000) unique,
	in_reply_to_id varchar(1000),
	subject varchar(1000),
	body text,
	created_ts timestamptz,
	author_name varchar(1000),
	thread_id bigint,
	foreign key (thread_id) references threads (thread_id)
);

-- CREATE INDEX idx_threads_embed_vector
-- ON threads USING hnsw (embed_vector vector_cosine_ops);

-- CREATE INDEX idx_messages
-- ON messages (thread_id);

CREATE INDEX idx_channel_members_user_id ON channel_members (user_id);
