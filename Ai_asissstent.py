from openai import OpenAI

client = OpenAI(api_key="YOUR_GROQ_API_KEY_HERE",
                base_url="https://api.groq.com/openai/v1")
def ai_asisstent(user_input,mode="explain"):
    """
    mode option:
    - explain : simple language main. 
    - summary : nota ka summary do.
    - poits : impotant point nikalo.
    - quiz : 3 qution banao.
    """
    system_promt = """
    you are a helpfull study asistent for student.
    you explain topic simple language.
    use short peragraph and bullit points when need
    """
    if mode == "explain":
        user_promt = f"explain the topic in simple word for bigginer\n\n{user_input}"
        
    if mode == "summary":
        user_promt = f"summariz the following nots with bullit points\n\n{user_input}"
    elif mode == "points":
        user_promt = f"in main se main points pakdo \n\n{user_input}"   
        
    elif mode =="quiz":
        user_promt = f"""creat a 3 qution from these topic.
        topic:
        {user_input}
        """
    else:
        user_promt= user_input
        
    response = client.chat.completions.create(
        model = "openai/gpt-oss-120b",
        messages = [
            {
                "role":"system",
                "content":system_promt
            },
            {
               "role":"user",
               "content":user_promt
            }
        ]
    )
    
    return response.choices[0].message.content
print("WELCOM TO AI STUDY ASISTENT")
print("modes: EXPLAIN | SUMMARY | POINTS | QUIZ")
print("TYPE EXIT TO QUIT \n")
while True:
    mode = input("SELECT THE MODES  : ")  
    if mode =="exit":
        print("bye bye")
        break  
    elif mode not in ["explain","summary","points","quiz"]:
        print("INVALID TEXT __ \n")
        continue
    text = input("ENTER THE TOPIC : ")             
    print("\n_________welcom ai asistent__")
    answer = ai_asisstent(text,mode)
    print("----------------------\n")
    print(answer)
