"""The reply length that the page talk and the page check both give the chat model.

REPLY_TOKENS is the number of tokens of the longest page reply (62 with the tokenizer that the first kit run of 10 December
learned, topic "The Hack Hour") plus 4. The chat program keeps 128 positions in all and the reply takes its share
(`--max-new-tokens`), so MESSAGE_TOKENS is what is left for the spoken message with its ChatML frame.
"""
CONTEXT = 128
REPLY_TOKENS = 66
MESSAGE_TOKENS = CONTEXT - REPLY_TOKENS
