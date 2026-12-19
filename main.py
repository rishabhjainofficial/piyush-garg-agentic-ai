import tiktoken

enc = tiktoken.encoding_for_model('gpt-4o')
print(enc.encode('Hello world'))