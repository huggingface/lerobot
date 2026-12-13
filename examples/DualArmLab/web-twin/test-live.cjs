/*
界面使用说明
1. 在 web-twin 目录运行 python3 live.py，浏览器打开 http://127.0.0.1:8765/。
   只用手动仿真和历史回放时，可直接双击 DualArmLab.html。
2. 手动仿真：拖动 J1–J6 滑块。取消“从臂跟随主臂”可单独选臂；“初始姿态”复位双臂。
   点“开始采集”，操作后点“停止采集”，再点“导出 CSV”。刷新前请导出，采集中不能换模式。
3. 实机同步：已有 DualArmLab 遥操程序输出日志时，点“实机同步”查看两臂实测值。
   等待表示还没有新数据；超时会保留最后姿态。页面只读，退出同步不会停止真实机械臂。
4. 历史回放：点“历史回放”查看内置示例，或“导入 CSV”载入本页导出的文件。
   点“播放”或拖动时间条，可调倍速。导入双臂 robot.csv 前先选择度数或旧版归一化。
5. 黑色为主臂，白色为从臂。J1–J5 显示度数，J6 为开度百分比，0% 表示闭合。
   左上角可切换自由、全局、从臂腕部和俯视视角。“复位视角”只改变镜头。
*/

const assert = require('node:assert/strict')
const {spawn} = require('node:child_process')
const {once} = require('node:events')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const {chromium} = require('playwright')

async function test(){
  const dir = fs.mkdtempSync(path.join(os.tmpdir(),'so101-live-'))
  const server = spawn('python3',['live.py','--port','0','--logs',dir],{stdio:['ignore','pipe','inherit']})
  let browser, timer
  try {
    const url = (await once(server.stdout,'data'))[0].toString().trim()
    assert.equal((await fetch(url+'feedback',{method:'POST'})).ok,false)
    assert.equal((await fetch(url+'feedback',{headers:{Origin:'https://example.org'}})).status,403)
    browser = await chromium.launch({args:['--enable-unsafe-swiftshader']})
    const page = await browser.newPage()
    const errors=[]
    page.on('pageerror',e=>errors.push(e.message))
    await page.goto(url)
    const status = text=>page.waitForFunction(t=>document.querySelector('#status').textContent.includes(t),text)
    await page.waitForSelector('#axes input')
    await page.click('#help')
    assert.match(await page.innerText('#guide'),/退出同步不会停止机械臂/)
    await page.click('#guide button')
    await page.locator('#axes input').first().fill('22')
    await page.selectOption('#view',{index:2})
    await page.click('#live')
    await status('等待')
    assert.equal(await page.locator('#axes input:visible, #record:visible, #home:visible').count(),0)
    let file=path.join(dir,'teleop_01.jsonl')
    const write = data=>fs.appendFileSync(file,JSON.stringify({...data,time:new Date().toISOString()})+'\n')
    const joints = a=>Object.fromEntries(a.map((v,i)=>['J'+(i+1),v]))
    const values = [15,-102,20,30,40,50,-12,-104.53,24,-80,12,3.19]
    const emit = ()=>write({event:'frame',leader:joints(values.slice(0,6)),follower:joints(values.slice(6)),command:joints(Array(6).fill(0))})
    timer=setInterval(emit,17)
    await status('只读')
    const readings=()=>page.locator('#axes output').evaluateAll(nodes=>nodes.map(n=>+n.value))
    assert.deepEqual(await readings(),[15,-12,-102,-104.53,20,24,30,-80,40,12,50,3.19])
    assert.match(await page.innerText('#error'),/从臂 J2/)
    clearInterval(timer)
    await status('超时')
    write({event:'frame',leader:{},command:{}})
    await status('不完整')
    assert.equal((await readings())[3],-104.53)
    write({event:'stop'})
    await status('结束')
    file=path.join(dir,'teleop_02.jsonl')
    values[7]=-30
    values[1]=-60
    timer=setInterval(emit,17)
    await status('只读')
    assert.equal((await readings())[3],-30)
    assert.equal(await page.innerText('#error'),'')
    await page.click('#manual')
    assert.equal(await page.locator('#view').evaluate(el=>el.selectedIndex),2)
    assert.ok(Math.abs(+(await page.locator('#axes input').first().inputValue())-22)<0.11)
    await page.click('#record')
    assert.ok(await page.isDisabled('#live'))
    await page.click('#record')
    await page.click('#history')
    await page.locator('#time').fill('50')
    await page.click('#live')
    await status('只读')
    await page.click('#history')
    assert.equal(await page.inputValue('#time'),'50')
    await page.waitForTimeout(650)
    assert.match(await page.innerText('#status'),/历史回放/)
    assert.equal(await page.isDisabled('#export'),false)
    assert.deepEqual(errors,[])
    console.log('PASS: read-only stream, measured pose, limits, timeout, invalid frame, stop and restart')
  } finally {
    clearInterval(timer)
    server.kill()
    if(browser)await browser.close()
    fs.rmSync(dir,{recursive:true,force:true})
  }
}
test().catch(e=>{console.error(e);process.exitCode=1})
