const assert = require('node:assert/strict')
const {readFile} = require('node:fs/promises')
const {pathToFileURL} = require('node:url')
const {chromium} = require('playwright')

async function test() {
  const browser = await chromium.launch({args:['--enable-unsafe-swiftshader']})
  try {
    const page = await browser.newPage({offline:true,viewport:{width:1280,height:800}})
    const errors = []
    page.on('pageerror',e=>errors.push(e.message))
    await page.goto(pathToFileURL(process.cwd()+'/DualArmLab.html').href)
    await page.waitForSelector('#axes input')
    const axis = i=>page.locator('#axes input').nth(i)
    const values = ()=>page.locator('#axes input').evaluateAll(nodes=>nodes.map(n=>+n.value))
    assert.equal(await page.innerText('#count'),'798 帧')
    const closed=-11.409534834*Math.PI/180
    const checkTargets=(data,fraction)=>{
      assert.ok(Math.abs(data[18]-fraction*0.785398163397)<1e-8)
      assert.ok(Math.abs(data[24]-(closed+fraction*(1.74533-closed)))<1e-8)
    }
    assert.equal((await values())[5],0)
    await page.click('#record')
    await axis(5).fill('100')
    await page.waitForFunction(()=>document.querySelector('#axes label:last-of-type output:last-child').value==='100.0')
    await page.click('#record')
    const endpoints=page.waitForEvent('download')
    await page.click('#export')
    const lines=(await readFile(await (await endpoints).path(),'utf8')).trim().split('\n')
    const first=lines[1].split(',').map(Number)
    checkTargets(first,0)
    assert.ok(Math.abs(first[12]-closed)<1e-8)
    checkTargets(lines.at(-1).split(',').map(Number),1)
    await page.click('#home')
    assert.equal((await values())[5],0)
    page.once('dialog',dialog=>dialog.accept())
    await page.click('#history')
    await page.locator('#time').fill('50')
    // Synthetic J4 is 8 degrees at t=2.5 s, rounded to the nearest encoder tick.
    assert.ok(Math.abs((await values())[3]-8)<0.11)
    // The synthetic follower lags by two frames. Check all targets before any slider input.
    const targets = async index=>{
      await page.selectOption('#arm',{index})
      return values()
    }
    const failures=[]
    await page.click('#manual')
    await page.uncheck('#link')
    const resumedLeader=await targets(0)
    const resumedFollower=await targets(1)
    if(resumedLeader.some((v,i)=>Math.abs(v-resumedFollower[i])>0.11))
      failures.push('Linked replay exit left different targets: '+JSON.stringify([resumedLeader,resumedFollower]))
    await page.click('#history')
    await page.click('#manual')
    assert.notDeepEqual(await targets(1),await targets(0),'Unlinked replay exit should preserve distinct poses')
    await page.check('#link')
    await axis(0).fill('25')
    await axis(5).fill('65')
    const leader = await values()
    await page.uncheck('#link')
    await page.selectOption('#arm',{index:1})
    await axis(0).fill('-20')
    await axis(3).fill('-15')
    await axis(5).fill('10')
    assert.notDeepEqual(await values(),leader)
    await page.check('#link')
    assert.deepEqual(await values(),leader)
    await page.uncheck('#link')
    await page.selectOption('#arm',{index:1})
    assert.deepEqual(await values(),leader)
    await page.check('#link')
    await page.click('#record')
    await page.waitForFunction(()=>document.querySelector('#export').textContent.includes('帧') &&
      parseInt(document.querySelector('#export').textContent.split('·')[1])>=4)
    await page.click('#record')
    const openings=await page.locator('#axes label').last().locator('output').allTextContents()
    if(openings.length!==2 || openings.some(v=>Math.abs(Number(v)-65)>0.2))
      failures.push('Expected 65% on both J6 readouts, got '+openings)
    assert.deepEqual(failures,[])
    const download = page.waitForEvent('download')
    await page.click('#export')
    const csv = await readFile(await (await download).path())
    const data = csv.toString().trim().split('\n')[1].split(',').map(Number)
    checkTargets(data,0.65)
    const upload = async (name,buffer)=>{
      await page.setInputFiles('#file',{name,mimeType:'text/csv',buffer})
      await page.waitForFunction(n=>document.querySelector('#title').textContent===n,name)
    }
    await upload('sim.csv',csv)
    await page.click('#play')
    await page.waitForFunction(()=>+document.querySelector('#time').value>0)
    await page.selectOption('#view',{index:2})
    const names = ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
    const header = ['state_ns',...['leader_','state_'].flatMap(p=>names.map(n=>p+n))]
    const row = [0,12,-45,22,60,-80,50,12,-45,22,60,-80,50]
    const robot = Buffer.from(header.join(',')+'\n'+row.join(','))
    await upload('robot.csv',robot)
    const pose = await values()
    pose.forEach((v,i)=>assert.ok(Math.abs(v-row[i+1])<0.11))
    await page.selectOption('#units','legacy')
    await upload('legacy.csv',robot)
    assert.ok(Math.abs((await values())[3]-57)<0.11)
    assert.deepEqual(errors,[])
    console.log('PASS: sample, relink, gripper, recording, replay, degrees and legacy CSV')
  } finally {
    await browser.close()
  }
}
test().catch(e=>{console.error(e);process.exitCode=1})
