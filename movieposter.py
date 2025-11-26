import json
import boto3
import base64 
import datetime

client_bedrock = boto3.client('bedrock-runtime')
client_s3 = boto3.client('s3')

def lambda_handler(event, context):
    # 1. Assign prompt into variable
    input_prompt = event['prompt']
    print(input_prompt)

    # 2. Invoke diffusion model from amazon
    response_bedrock = client_bedrock.invoke_model(
        contentType="application/json",
        accept="application/json",
        modelId="amazon.nova-canvas-v1:0",
        body=json.dumps({
        "taskType": "TEXT_IMAGE",
        "textToImageParams": {
            "text": input_prompt
            # You can also add "negativeText": "bad quality, low res" here
        },
        "imageGenerationConfig": {
            "numberOfImages": 1,   # Required: 1 to 5
            "quality": "standard", # or "premium"
            "cfgScale": 8.0,       # Standard for Titan is usually around 7-8
            "height": 512,         # Supported: 512, 768, 1024 (and variations)
            "width": 512,
            "seed": 0              # Optional: 0 to 2147483647
        }
    })
    )
    print(response_bedrock)

    response_bedrock_body = json.loads(response_bedrock.get('body').read())
    print(response_bedrock_body)

    # 3. Decode image using base64
    response_bedrock_final_image=base64.b64decode(response_bedrock_body['images'][0])
    print(response_bedrock_final_image)

    # 4. store this image into s3 bucket
    poster_name = "posterName"+datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    response_s3 = client_s3.put_object(
        Bucket="poster-imagegeneration-dev-us-east-1",
        Body=response_bedrock_final_image,
        Key=poster_name
    )

    # 5. Generate presigned URL
    response_presigned_url = client_s3.generate_presigned_url(
        ClientMethod='get_object',
        Params={
            'Bucket': 'poster-imagegeneration-dev-us-east-1',
            'Key': poster_name
        },
        ExpiresIn=3600
    )

    return {
        'statusCode': 200,
        'body': response_presigned_url
    }
