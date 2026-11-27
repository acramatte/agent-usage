-- Built into conversation_summaries.db by the tests (columns Antigravity's table has, trimmed).
create table conversation_summaries (conversation_id text, workspace_uris text not null,
  parent_conversation_id text not null default '');
-- G2 is a subagent known only from its descriptor under G1.
insert into conversation_summaries values
  ('G1', '["file:///work/my%20app"]', ''),
  ('G2', '["file:///work/my%20app"]', '');
